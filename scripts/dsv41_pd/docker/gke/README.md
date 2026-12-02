# dsv41-pd 1P1D on GKE（zzl-tpu-gke），toy proxy 与 llm-d 两种入口

把 `../` 的 dsv41-pd 镜像（`4b0fb058d`）部署到 GKE 集群 `zzl-tpu-gke`（us-central1），P、D 各占一台 4 芯片 v7x。
入口有两个，指向同一套 P/D：镜像自带的 toy proxy（P pod 的 `:8000`），以及按 DP rank 路由的 llm-d（`llmd/`）。

## 文件

| 文件 | 作用 |
|---|---|
| `dsv41-pd-gke.yaml` | P（Deployment，含 proxy 容器）、D（Pod）和 `dsv41-p` / `dsv41-d` / `dsv41-proxy` 三个 Service |
| `dsv41-pd-fallback.yaml` | P 的 2x2x2 备用 Deployment（平时 0 副本）和自动切换的 watcher（`dsv41-p-failover`） |
| `priorityclass.yaml` | `zzl-tpu-workload`（1000，抢占占位 pod）、`zzl-tpu-workload-high`（1100，备用 P 抢占 1000 的负载） |
| `deploy_gke.sh` | apply → 等 P/D/proxy 就绪 → 冒烟 → PD logprob 检查（3k–300k） |
| `llmd/llmd_up.sh` | 在运行中的 P/D 上接 llm-d：转发层、sidecar、标签、router（P 或 D 重建后要重跑） |
| `llmd/dp_rank_shim.py` | 每个 DP rank 一个端口的转发层；`--reuse-prompt-ids`（P）、`--decode-router`（D） |
| `llmd/router-values.yaml` | llm-d router 的 helm values（InferencePool 8 个端口，EPP 插件链） |
| `llmd/llmd_agentx.sh` | 在 `dsv41-bench` pod 里跑 AgentX（同镜像 `bench` 角色的参数），每 30 s 抓 P/D 的 `/metrics` |
| `llmd/compare_chain.sh` | llm-d、toy proxy 背靠背各跑一轮 |

## 放置

| 角色 | 节点池 | 说明 |
|---|---|---|
| P + proxy | `v7x4`（2x2x1，**Spot**） | 被回收后由 watcher 切到 `zzl-np-tpuv7-8`（2x2x2，DWS）的一台主机，单机模式运行；不自动切回 |
| D | `zzl-np-tpuv7-4q`（2x2x1，DWS） | 用优先级抢占占位 pod `zzl-tpuv7-4q-job` |

- 镜像推在 `us-central1-docker.pkg.dev/tpu-launchpad-playground/zzl-images/dsv41-pd:4b0fb058d`。
- P 的编译缓存放 NFS（`/zzlfs/temu/gke-dsv41-cache/p`），换节点后有缓存约 20 分钟可用；D 用节点本地盘。
- 2x2x2 上的备用 P 会抢占同优先级以下的负载（例如 GLM 的两机 Job，它 `backoffLimit: 0`，会整体失败）。

```bash
kubectl apply -f priorityclass.yaml
bash deploy_gke.sh                         # P/D 冷启动约 50 / 90 分钟
kubectl apply -f dsv41-pd-fallback.yaml    # Spot 回收时自动切到 2x2x2
bash llmd/llmd_up.sh                       # 可选：llm-d 入口 http://llmd-epp.default.svc.cluster.local:8081
# 手动切回 v7x4：kubectl scale deploy/dsv41-p-fallback --replicas=0 && kubectl scale deploy/dsv41-p --replicas=1
```

## docker run → pod

| docker | pod spec |
|---|---|
| `--privileged` | `securityContext.privileged`（`/dev/vfio`） |
| `--net=host` | `hostNetwork`（启动脚本用 `hostname -I` 取 IP；Raiden 端口） |
| `--ipc=host` | `hostIPC`（`/dev/shm`：Engram 共享表约 190 GB） |
| `-v …:/cache` | P：NFS；D：hostPath `/var/tmp/dsv41-cache` |
| `--ulimit memlock/nofile` | 这些节点上 containerd 默认已是 unlimited / 1048576 |

## 踩过的坑

- **D 不能用 :8200**：GKE 节点的 `otelsvc` 在主机网络上占着 `127.0.0.1:8200-8203`，hostNetwork 的 D 报 `Address already in use`。D 用 `EXTRA_ARGS=--port 8300`（追加在 `vllm serve` 末尾，覆盖脚本里的 8200），proxy 用 `DECODE_PORT=8300`。
- **GKE Warden 每个 TPU pod 只允许一个 `gke-tpu-topology` 值**，所以 2x2x1 和 2x2x2 不能写进同一个 Deployment，备用 P 单独一个 Deployment。
- **占位 Job 的 `backoffLimit`**：被抢占的 pod 计入失败次数，`zzl-tpuv7-8-job` 原来 6 次且已失败 6 次，再抢占一次整个 Job 就 Failed、不再重建占位 pod。抢占前调到 1000（`deploy_gke.sh` 对 4q 的 Job 会做）。
- **占位 pod 重建有退避**（连续失败后最长约 6–10 分钟），期间节点是空的，给 DWS 节点加了 `cluster-autoscaler.kubernetes.io/scale-down-disabled=true`。
- **ephemeral 容器里的 PID 1 收不到容器内发的信号**（SIGTERM 被忽略、SIGKILL 不生效）：换转发层要从节点的 PID 命名空间里 `kill -9`（`llmd_up.sh` 用 node debug pod 做）。
- 删 Pod/Job 后旧 pod 还在 Terminating 时别把它当成新 pod（会误判就绪）。

## llm-d：结构

```
client → Envoy :8081 → EPP（16 个端点：P 的 rank 0-7 + D 的 rank 0-7）
  → D 节点 llm-d sidecar :8110+i（DP 模式，每个 rank 一个监听端口）
      ├─ 先 P 节点转发层 :8110+j → X-data-parallel-rank: j → P vLLM :8100
      └─ 再 D 节点转发层 :8310+i → toy 的 D 路由选 rank → D vLLM :8300
```

vLLM 的 DP8 只有一个 API 端口，靠 `X-data-parallel-rank` 指定 rank；llm-d 的 DP 支持要求每个 rank 一个端口。
转发层把每个端口固定到一个 rank，`/metrics` 只返回该 rank（`engine="i"`）的指标，于是 EPP 能按 rank 做前缀亲和。

和 toy proxy 对齐用到的改动：

| 改动 | 对应 toy proxy | 解决的问题 |
|---|---|---|
| 转发层：每个 DP rank 一个端口 | 前缀路由按 rank 记账 | 不按 rank 时 P 命中 26%，1.84 req/s |
| EPP prefill：`affinityThreshold` 0.80 → 0.05，前缀 10 : 负载 1 | 最长前缀优先 | 16% 的轮次（命中比例 < 80%）被发到最闲的 rank |
| EPP prefill：关 TTFT 负载闸门（`maxTTFTPenaltyMs: 0`） | `PROXY_PREFIX_MIGRATE_FACTOR=0` | 闸门放弃亲和占 6% |
| D 转发层 `--decode-router`（移植 `_DecodeRouter`，slack 2） | `PROXY_DECODE_ROUTING=1` | EPP 的加权打分表达不了"差超过 2 才换"：前缀权重高则 D 负载不均（16.1/6.1），低则 D 命中掉到 56% |
| P 转发层 `--reuse-prompt-ids` | `PROXY_REUSE_PROMPT_IDS=1` | D 每个请求重新套模板、分词（约 0.35 s / 13 万 token） |
| token id 以 base64 int32 穿过 sidecar | — | Go `encoding/json` 处理 10^5 个整数的数组慢，TTFT 差距随请求变大 |
| 转发层连接：上游空闲 3 s 丢弃、断连重试一次、对 sidecar 保活 120 s | — | 500 错误（vLLM 5 s keep-alive、Go sidecar 90 s 空闲连接） |

## 结果（AgentX c512 3600 s，同一套 P/D，P 在 2x2x2 主机上，2026-11-26）

| 入口 | req/s | 输出 tok/s | TTFT 平均 / P50 / P90 / P99 (s) | ITL 平均 (ms) | P / D 命中 | D rank 负载 最多/最少 |
|---|---|---|---|---|---|---|
| toy proxy | 8.98 | 9,375 | 2.06 / 1.12 / 2.09 / 17.5 | 10.4 | 94.2% / 76.4% | 13.0 / 9.7 |
| toy proxy（重跑） | 8.98 | 9,386 | 2.16 / 1.11 / 2.12 / 20.0 | 10.4 | 94.2% / 76.3% | 13.0 / 9.6 |
| llm-d，不按 rank | 1.84 | 1,867 | — / 132 / 212 / — | 6.5 | 26% / — | — |
| llm-d，按 rank，指南默认插件链 | 7.95 | 8,159 | — / 1.49 / 7.71 / — | 11.2 | 86.7% / 70.2% | 16.1 / 6.1 |
| + prefill 对齐、D 加权 1:2、复用 ids | 8.81 | 9,218 | — / 1.28 / 2.48 / — | 11.4 | 94.2% / 55.8% | 14.8 / 9.2 |
| + D 转发层用 toy 的 D 路由 | 8.98 | 9,394 | 2.11 / 1.22 / 2.33 / 17.8 | 10.4 | 94.3% / 76.1% | 12.8 / 9.4 |
| **+ ids 打包（当前）** | **8.96** | **9,376** | **2.07 / 1.18 / 2.25 / 18.5** | **10.4** | **94.2% / 76.2%** | **12.8 / 9.4** |

镜像在 VM 上（toy proxy）为 8.98 req/s，与 GKE 一致。

现状：吞吐、ITL、两侧命中率、D 负载分布、TTFT 平均 / P95 / P99 与 toy proxy 一致；TTFT P50 / P90 还高约
0.065 / 0.14 s（6–7%），随请求变大而增加。P、D 服务端看到的排队和处理时间两边相同，差在 llm-d 多出的几跳：
Envoy 要把整个请求体交给 EPP 解析后才转发（前缀亲和离不开），sidecar 用 Go 标准库解析一次、编码两次请求体，
外加两个本地转发层。

注意：吞吐压测中不要抓 xprof；aiperf 经 llm-d 抓的 `/metrics` 只是某一个 rank 的（EPP 日志里的
`parsing response: invalid character '#'` 就是它），P/D 的完整指标用 `llmd_agentx.sh` 直接抓。

## 2P1D：两个 Spot P + 一个跨两台主机的 DP16/EP16 D（`2p2d/`）

| 角色 | 放置 | 文件 |
|---|---|---|
| P × 2 | `v7x4`（Spot）两台，StatefulSet `ds2p2d-p`，每个 pod 有 prefill + `p-shim` | `2p2d/ds-2p2d.yaml`（`ds2p2d-d` 缩到 0） |
| D × 1 | 2x2x2 两台主机：`zzl-np-tpuv7-8`（DWS）或 `zzl-np-tpuv7-8s`（Spot，0–2 台自动扩缩），StatefulSet `ds2p2d-d16`：host 0 带 API（rank 0-7），host 1 headless（rank 8-15） | `2p2d/ds-d16.yaml`、`2p2d/d16_launch.sh` |
| 入口 | helm release `llmd2`，InferencePool 选 `llm-d.ai/guide=dsv41-2p2d` | `2p2d/router-values-2p2d.yaml` |

- D 的启动参数照 CI 的 `dsv41_flash_dp16_c768_decode`：`TPU_MULTIHOST_BACKEND=mp`、push kernel、静态 EPLB `dsv41_flash_dp16_c768`；
  Engram 用 `TPU_DEEPSEEK_V41_ENGRAM_HBM=off`（`auto` 在 EP16 选 `first`，镜像里没有 KV block 对齐的修复，Raiden 不接受 KV 池），
  KV 传输沿用 Raiden。`d16_launch.sh` 去掉 `start_1p1d_epic.sh` 的单机绑定后启动。
- D 的两台主机各有 sidecar + `d-shim`（`--rank-offset 0/8`），EPP 看到 D 的 16 个端点，按 rank 数分流。
- `p-shim` 的额外参数在 ConfigMap `ds2p2d-shim` 的 `p_extra_args` 里（现在是 `--p-balance 16`），改完等约 1 分钟，
  `kubectl exec <pod> -c p-shim -- pkill -f dp_rank_shim` 只重启转发层。
- `check_2p1d.sh`：等 P/D 就绪（节点 Ready、pod 不在删除中）→ 冒烟 → PD logprob → `BENCH=1` 时开压测。
  `ab_warmup.sh` / `warmup_report.py`：P 转发层开关的 warmup 对比。

坑：

- **`/metrics` 连接泄漏**（已修）：EPP 每秒多次抓每个端点，转发层原来逐次转给上游，没有超时也不合并。DP16 head 的 `/metrics`
  有 16 个引擎、两台主机的转发层都打它，响应慢，请求越积越多；12 小时后每台 D 主机约 2.8 万个连接到 `:8300`，临时端口用光，
  D 请求报 `Cannot assign requested address`，head 的 `/metrics` 也不再响应（只能重建 D）。现在 8 个端口共享一次上游抓取，
  缓存 0.5 s，超时 5 s。
- **AgentX 的 warmup 里任何一个请求失败，aiperf 就中止整轮**（`warmup_failure`）：P 被 Spot 回收、D 出错都会让这一轮作废。
- AgentX scenario 要求 `--benchmark-duration >= 900`；只测 warmup 时用 `AIPERF_EXTRA=--unsafe-override`。
- Spot 节点被回收后 pod 状态会短时间仍显示 ready，就绪判断要同时看节点。
- `llmd` 和 `llmd2` 两个 release 不能共存（chart 的 ConfigMap `envoy` 名字固定）。

### P 转发层的延迟绑定（`--p-balance 16`）

AgentX 开头的 warmup 是每条轨迹一个 `max_tokens=1` 的冷请求（c1024 约 1100 个、2.07 亿 token，最长 87.5 万 token），
10 s 内全部到达。原来每个请求到达时就绑定 rank，进 vLLM 队列后不能再挪；prefill 时间随长度超线性增长，按 token 数分不平，
最后只剩一两个 rank 在跑，其余空闲（c1024 到 warmup 90% 的时间点 16 个 rank 只剩 1 个在跑）。
`--p-balance 16`：本 rank 和其他 rank 都没有缓存前缀的请求，在 rank 满（16 个 running，即 P 的 `max-num-seqs`）时留在转发层排队，
哪个 rank 先空出来交给哪个；有前缀命中的照旧发到它的 rank，之前被挪走的对话跟到新 rank。

| 2P1D c1024 warmup | 时长 | 前 8.9 分钟完成 |
|---|---|---|
| 关 | 16.7 分钟 | 890 个请求 / 1.13 亿 token |
| 开 | 11.5 分钟（完整压测里实测） | 1051 个 / 1.73 亿 token |

### 结果（AgentX 3600 s，经 llm-d，2026-11-27）

| 配置 | 芯片 | req/s | 输出 tok/s | TTFT 平均 / P50 / P90 / P99 (s) | ITL 平均 / P50 (ms) | P / D 命中 | D rank 负载 最多/最少 | warmup |
|---|---|---|---|---|---|---|---|---|
| 1P1D（EP8 D），c512 | 8 | 8.96 | 9,376 | 2.07 / 1.18 / 2.25 / 18.5 | 10.4 / — | 94.2% / 76.2% | 12.8 / 9.4 | 16.6 分钟 |
| 2P1D（EP16 D），c1024，`--p-balance 16` | 16 | 18.24 | 19,044 | 2.05 / 1.11 / 2.12 / 17.8 | 11.0 / 10.5 | 94.7% / 64.7% | 13.8 / 9.3 | 11.5 分钟 |

D 命中率低于 1P1D：D 的两台主机各自在本机 8 个 rank 里选，同一对话后续轮次被 EPP 发到另一台主机时用不上之前的前缀。
改进方向：两台主机的 sidecar 交给同一个转发层，在 16 个 rank 里统一按 toy 规则选。

### D 的统一路由和 EPLB（2026-11-28 — 11-29）

路由：两台 D 主机的 `d-shim` 不再各自选 rank。host 0 的转发层在 16 个 rank 里统一选（`--decode-router-ranks 16`），
host 1 把请求中继给它（`--decode-relay`），参数在 ConfigMap `ds2p2d-shim` 的 `extra_args.<pod>`（`shim_configmap.sh`）。
选 rank 用 `--decode-policy bounded`：某个 rank 的负载超过平均值加 slack 才挪走，挪时选前缀最长的 rank。

EPLB：每轮由 `exp_d16.sh <名字> envs/<x>.env` 换 D 的 `d16_env.sh` 并重建 D；`bench_until_valid.sh` 只重跑压测，
直到 aiperf 错误率 < 0.5%、请求数 > 3 万，而且压测期间 P/D pod 都没有重建或重启（Spot P 被回收不一定表现为错误，但会把数字带偏）。

| 编号 | D 配置 | req/s | 输出 tok/s | TTFT P50 / P90 (s) | ITL 平均 / P50 (ms) | P / D 命中 |
|---|---|---|---|---|---|---|
| — | 每台主机各自路由，静态 c768 | 18.24 | 19,044 | 1.11 / 2.12 | 11.0 / 10.5 | 94.7% / 64.7% |
| — | 16 rank 统一路由（toy 规则） | 18.57 | 19,453 | 1.12 / 2.09 | 9.7 / 9.5 | 94.8% / 74.3% |
| E0 | + bounded 策略（`envs/static_c768.env`） | 18.83 | 19,775 | 1.07 / 2.00 | 9.0 / 8.8 | 94.8% / 88.1% |
| E1 | 动态 EPLB，镜像原样（`envs/dynamic_eplb.env`） | 18.78 | 19,694 | 1.08 / 2.00 | 9.2 / 9.0 | 94.8% / 88.0% |
| E1b–d | 动态 EPLB，门槛 0.1（`envs/dynamic_eplb_relaxed.env`），3 次 | 18.91–18.97 | 19,846–19,916 | 1.07–1.09 / 1.99–2.02 | 8.8–8.9 / 8.6–8.7 | 94.8% / 88.2–88.4% |
| **E2** | **AgentX 静态布局**（`envs/agentx_layout.env`） | **18.91** | **19,822** | 1.09 / 2.06 | 8.9 / 8.6 | 94.8% / 87.8% |
| E2 复测（12-02） | 同 E2，镜像 `4b0fb058d` | 18.91 | 19,847 | 1.07 / 2.04 | 8.9 / 8.6 | 94.8% / 88.0% |
| **新镜像（12-02）** | **同 E2，镜像 `30911ae55`（合入上游 #3948 / #3954 / #3959）** | **19.42** | **20,442** | **0.91 / 1.70** | **7.9 / 7.7** | 94.9% / 88.6% |

- **默认用 E2 的 AgentX 静态布局** `dsv41_flash_dp16_agentx_c1024`（`src/vllm_torchtpu/expert_placements/`；
  镜像 `4b0fb058d` 里没有，`envs/agentx_layout.env` 从 NFS 的 `/dump/layouts/` 读）。和动态 EPLB（门槛 0.1）在误差内一样，
  但不需要 `eplb_hook/`，运行时也不改布局。
- 镜像的动态 EPLB 只在每个 rank 至少有 0.8 × `max_num_seqs`（约 51）个请求时采样；D 每个 rank 只有 7–12 个，原样不会触发（E1）。
  `eplb_hook/sitecustomize.py` 把门槛降到 0.1 后，warmup 刚结束 3 秒内收敛 5 代布局然后冻结。
- AgentX 布局怎么来的：E1d 用钩子全程采集动态 EPLB 的专家负载计数（读回是异步的，要先 `issue_now()` 再 `flush()` + `snapshot()`，
  否则冻结后读到的全是旧值），`solve_agentx_layout.py` 按 110 段 × 2000 步求解。离线（`check_layout.py`）moe_lb 从 c768 的 2.95
  （和不做布局的 3.04 差不多）降到 1.21，每层 MoE 最慢 rank 预测 203.7 → 175.2 µs（−14%）。端到端几乎看不出来：
  D 每个 rank 只有 7–12 个请求，MoE 不是瓶颈。
- 路由的收益远大于 EPLB：D 命中 64.7% → 88%，ITL 11.0 → 9.0 ms；EPLB 再从 9.0 降到 8.8–8.9 ms。
- 新镜像 `30911ae55`：ITL 8.9 → 7.9 ms（−11%，#3948 的 packed decode tail / SparseCore score gather），TTFT P50 1.07 → 0.91 s，
  req/s +2.7%。E2 复测和 11-29 的 E2 相差 < 0.2%，配置可复现。

运维：

- DWS 预订 7 天到期（`maxRunDurationSeconds` 604800），到点节点被收回、ProvisioningRequest 被删，节点不会自己回来；
  重新排队一般要约 10 天。Spot 池 `zzl-np-tpuv7-8s`（`--tpu-topology 2x2x2 --spot`，placement policy `zzl-tpu7x-wp-2x2x2`）
  建成 0–2 台自动扩缩，D pending 时由集群自动扩缩一直重试（直接建 2 台遇到 GCE_STOCKOUT 会让节点池进 ERROR，只能删掉重建）。
  `ds-d16.yaml` 两个池都接受，podAffinity 保证两台主机在同一个池（同一个切片）。D 在 Spot 上时，一台被回收整个 D 重启，冷启动约 1 小时。
- `check_2p1d.sh` 的 EPP 端点数按 EndpointSlice 里 Ready 的 pod × 8 计（EPP 日志里没有端点列表）。


### 测试流程（当前，2026-12-02）

代码：`cszhz/dsv41-1p1d`，镜像 `dsv41-pd:30911ae55` = 本分支 + 上游 `epic/dsv41` `c7f83ed8be`（#3948、#3954、#3959）的合并；
部署 yaml（`ds-2p2d.yaml`、`ds-d16.yaml`）已指向它。D 用 E2 的 AgentX 静态布局（ConfigMap `ds2p2d-d16` 的 `d16_env.sh`
= `envs/agentx_layout.env`），Engram 在 host，KV 传输 Raiden，入口 llm-d `llmd2`。

1. **部署**（首次）：`bash 2p2d/deploy_2p2d.sh`（P 的 StatefulSet、shim ConfigMap、llm-d router），`kubectl apply -f 2p2d/ds-d16.yaml`
   （D）；之后 `ds2p2d-d` 保持 0 副本。D 的节点来自 DWS 池或 Spot 池，没有节点时 pod Pending，由集群自动扩缩重试。
2. **压测**：`bash 2p2d/bench_until_valid.sh <名字> [重试次数，默认 8]`。每次尝试：
   - `check_2p1d.sh`：等 4 个 pod 就绪（容器 ready、没在删除、所在节点 Ready）→ 核对 EPP 端点（应为 32 = 4 个 pod × 8 rank）
     → 冒烟 → PD logprob 检查（经 llm-d 与直连 D 对比 3K / 20K / 100K token 的 logprob，失败就不压测）
     → 在 `dsv41-bench` pod 里启动 `llmd/llmd_agentx.sh`。
   - aiperf：`--scenario inferencex-agentx-mvp`，数据集 `semianalysis_cc_traces_weka_062126`，`--concurrency 1024`，
     `--benchmark-duration 3600`，`--cache-bust first_turn_prefix`，`--system-idle-gap-cap-seconds 10`，
     `--trajectory-start-min/max-ratio 0.0/1.0`，`--random-seed 2026110501`，流式、`ignore_eos`、按服务端 token 计数。
     开头 warmup 约 1,103 个冷请求（每条轨迹一个，约 2 亿 token），约 11 分钟，不计入结果；任一 warmup 请求失败整轮作废。
   - 有效：aiperf rc 0、错误率 < 0.5%、请求数 > 3 万、压测期间 4 个 pod 都没有重建或重启；否则等 pod 恢复后重试。
     每 30 s 抓一次 P / D 的 `/metrics`。
3. **结果**：`/zzlfs/temu/results/bench-<名字>-<时间>.txt` 里的 `RESULT` 行（req/s、输出 tok/s、TTFT P50/P90、ITL、P/D 前缀命中、
   D rank 负载）和 warmup 统计；明细在 `/zzlfs/temu/results/agentx-c1024-gke-2p1d-d16-llmd-<时间>/`
   （`artifacts/profile_export_aiperf.json`、`aiperf.log`、`metrics/`）。

### 换镜像（2026-12-02 的做法）

1. 合并代码到 `cszhz/dsv41-1p1d`，在 TPU 机器上跑相关 kernel 测试（这次是 `tests/kernels/deepseek_v41/test_csa2_pipeline.py`，
   单机要设 `TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1 TPU_VISIBLE_DEVICES=0,1,2,3`）。
2. `REPO=<本地仓库> BRANCH=cszhz/dsv41-1p1d bash ../build_image.sh`（Ubuntu 24.04、有 `.venv-epic` 的主机），
   `docker tag` + `docker push` 到 `us-central1-docker.pkg.dev/tpu-launchpad-playground/zzl-images/dsv41-pd:<sha>`。
3. 不要 `kubectl apply -f ds-2p2d.yaml`（会把 `ds2p2d-d` 拉回 2 副本）：
   `kubectl set image sts/ds2p2d-p prefill=<镜像> p-shim=<镜像>`、`kubectl set image sts/ds2p2d-d16 decode=<镜像> d-shim=<镜像>`，
   然后同时删 4 个 pod（D 的两台主机必须一起起）。pod 回到原节点，冷启动约 27 分钟（新代码要重新编译）。
4. 把两个 yaml 里的镜像 tag 改成新的再提交。P 的编译缓存在 NFS `/zzlfs/temu/gke-dsv41-cache/2p2d-p`，旧镜像的缓存目录可以删
   （`TPU_RAIDEN_ADVERTISE_HOST` 进了编译 hash，每个 P pod 换 IP 都会多一份）。

### 启动参数 vs 参考配置（2026-12-02，从运行中 pod 的 vllm 命令行和环境变量读出）

参考配置是 CI serving benchmark 的单机 Prefill / Decode（`scripts/dsv41_bench/server_steps/sweep/`），不是 P/D 分离。

| 项 | 参考 Prefill | 2P1D 的 P | 参考 Decode | 2P1D 的 D |
|---|---|---|---|---|
| 物理 v7x / 主机 | 4 / 1 | 4 / 1（× 2 个 P） | 8 / 2 | 8 / 2 |
| TP / DP / EP | 1 / 8 / 8 | 1 / 8 / 8 | 1 / 16 / 16 | 1 / 16 / 16 |
| 每 rank 最大请求数 | 16 | 16 | 48 | **64** |
| Target 预编译行数 | 128、2048 | **128、256、2048** | 96、192、288、2048 | **16、48、96、144、192、288、384、2048** |
| Engram | CPU offload | CPU offload | HBM first | **CPU offload**（`TPU_DEEPSEEK_V41_ENGRAM_HBM=off`） |
| EPLB | prefill_only（动态） | **未开** | decode_only（动态） | **静态 AgentX 布局** `dsv41_flash_dp16_agentx_c1024` |

两边相同：block 256、gpu-memory-utilization 0.85、FP8 KV + FP8 indexer、CED + fused_ep_w4a8、DSpark K=5、DVFS 7、chunk 2048；
D 用 push kernel（同参考 decode）。2P1D 额外有：Raiden KV 传输（P `kv_producer` / D `kv_consumer`），D 开
`TPU_DSPARK_SAMPLED_DRAFT=1`。

差异来由：

1. D 的 Engram 在 host：旧镜像 `4b0fb058d` 缺 KV block 对齐修复，`first` 时 Raiden 不接受 KV 池。`30911ae55` 合了上游，
   修复可能已在，**未验证**。
2. D 的 64 条 / 多档位：1P1D 时代 entrypoint 的默认值。AgentX 下 D 每个 rank 只有 7–12 个请求，小档位（16、48）用得上；
   参考的 96 / 192 / 288 对应 CI 每 rank 48 条满载。
3. D 的 EPLB：动态 EPLB 只在每个 rank ≥ 0.8 × max_num_seqs 时采样，D 的负载达不到（E1），改用 E2 离线解出的静态布局，
   和放宽门槛的动态 EPLB 在误差内一样。
4. P 未开 prefill_only EPLB、档位多 256：P 的启动没设 EPLB 环境变量，256 档是 1P1D 启动脚本默认值。**GKE 上没测过对比。**

对齐参考的待测项（各跑一次 c1024，对比 `30911ae55` 的 19.42 req/s）：
P 开 `TPU_MOE_EPLB_DYNAMIC=1 TPU_MOE_EPLB_MODE=prefill_only`、档位改 [128, 2048]；
D 改 Engram `first`（同时验证 Raiden 接受 KV 池）、max-num-seqs 48、档位 [96, 192, 288, 2048]、动态 decode_only EPLB
（按 E1，D 负载达不到采样门槛，动态 EPLB 大概率不触发）。
