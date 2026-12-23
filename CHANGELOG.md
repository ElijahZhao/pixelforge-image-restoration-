# Changelog

本项目的所有重要变更均记录于此文件。

格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [1.13.4] - 2026-12-23

**修复让 CI 连续失败三次提交的测试缺陷**。

### Fixed
- **CI 的 `pytest` job 从 `0ff68b9` 起一直是红的**（`tests/test_api_guards.py`）。`test_real_checkpoints_load_under_the_restricted_unpickler` 断言 `models/*.pth` 必须存在，但这些是训练产物、被 `.gitignore` 排除（`models/*.pth`、`models/**/*.pth`），干净 checkout 里一个都没有，于是 `assert checkpoints` 失败。**本地一直是绿的**，因为本地留着训练产出的 `.pth`——与 1.13.3 里 `httpx2` 那次同一个模式：本地环境掩盖了只有干净环境才暴露的缺陷。这次是在干净 clone 里跑出来的，不是靠读代码推断。

  现改为：存在真实权重时照常验证，不存在时 `skip` 并说明原因。同时新增 `test_restricted_unpickler_accepts_this_projects_checkpoint_shape`，用一份合成 checkpoint 验证 `weights_only=True` 不会拒绝本项目的 checkpoint 结构（`state_dict` + 标量元信息）——否则 CI 上关于安全加载器的守卫会完全消失。

  复验：在干净 clone（无 `models/*.pth`）里按 CI 的原命令跑，step 5 `116 passed, 2 skipped`、覆盖率 87.43%（门槛 75%），step 6 `train.tests.run_tests` 70/70。本地（有 `.pth`）`117 passed, 1 skipped`。

- **依赖审计 job 首次转绿**（`.pip-audit-ignore`、`.github/workflows/ci.yml`）。1.13.3 之后 audit job 仍失败，因为 `pip-audit` 并不读取 `.pip-audit-ignore`（已查 2.10.1 源码确认，只有 `--ignore-vuln`）；现把清单展开为 `--ignore-vuln` 传入，并把漏洞服务显式固定为 `osv`——默认的 `pypi` 可能以不同 ID 体系报告，而 `has_any_id` 只匹配 `{id} | aliases`，清单里的 ID 若该服务从不报告，忽略会静默失效。实测 `66519e5` 的 audit job 为 success。

## [1.13.3] - 2026-12-22

**升级 torch 并修复上一轮误删的测试依赖**。

### Fixed
- **CI 的 API 测试会在收集阶段直接失败**（`requirements-dev.txt`、`requirements-dev.lock.txt`）。上一版移除 gradio 依赖树时，把 `httpx2` 一并删掉了，而 `starlette` 1.7.0（锁文件固定版本）的 `TestClient` 已从 `httpx` 换成 `httpx2`——`tests/test_api_guards.py`、`test_api_smoke.py`、`test_inference_integration.py` 三个模块全部报 `The starlette.testclient module requires the httpx2 package to be installed` 而无法收集。**本地测试一直是绿的**，因为本地 `starlette` 是 0.50.0（仍用 `httpx`），掩盖了这个问题；只有干净环境的 CI 会暴露。现把 `httpx2` 作为测试依赖补进 `requirements-dev.txt` 并重新生成锁文件（新增 `httpx2`/`httpcore2`/`truststore`/`anyio`/`h11`/`typing-extensions`，**其余包版本零漂移**）。它只是测试依赖：服务本身不装也能正常启动并提供推理。

### Changed
- `torch` 2.4.1+cpu → **2.6.0+cpu**、`torchvision` 0.19.1+cpu → **0.21.0+cpu**（`requirements-serve.txt`、`requirements.lock.txt`、`Dockerfile`、CI 三个 job）。`sympy` 1.14.0 → **1.13.1**（torch 2.6.0 硬性要求 `sympy==1.13.1`，属于降级；sympy 是 torch 的编译期依赖，推理路径不调用）。
- **为什么只升到 2.6.0**：PyTorch 官方 CPU 索引中 **Python 3.11 的最高版本就是 2.6.0+cpu**（2.7.0 及以上需要更高 Python）。OSV 逐条比对 ID：升级后**消除 6 条**（`PYSEC-2024-259`、`PYSEC-2025-189`、`PYSEC-2025-190`、`PYSEC-2025-192`，以及重复计数的 `PYSEC-2025-41` 两条）、**新增 4 条**（`PYSEC-2025-199`～`202`，这些漏洞的影响范围覆盖 2.6.0），**净减 2 条**。其余需要 Python 3.12+ 才能继续升级，属于更大改动（会与 CI 的 3.11、论文记录的 Py 3.11/3.13 环境不一致）。

### 复验
- **推理输出逐字节一致**。用同一份基准脚本（固定随机种子，SR×2 / SR×4 / 低光三个模型）对比三个 torch 版本，输出张量的 sha256 **完全相同**，sum/mean 差异为 **0**：

  | 用例 | torch 2.4.1+cpu（容器） | torch 2.6.0+cpu（容器） | torch 2.10.0+cu128（本地） |
  |---|---|---|---|
  | sr_scale2 | `241f886b70…` | `241f886b70…` | `241f886b70…` |
  | sr_scale4 | `b004996e45…` | `b004996e45…` | `b004996e45…` |
  | lowlight | `48ce69ecc9…` | `48ce69ecc9…` | `48ce69ecc9…` |

  这比 `paper/FACTS.md` 记录的口径更强（那里只说到"四项统计量差 0.0，1e-6 精度"，因为归档里没有存两边的张量 sha256）。**因此升级不改变任何推理结果，论文报告的数字不受影响**；论文中"跨环境一致性只在 PyTorch 2.10/2.11 与 CPU/GPU 间验证过"的限定声明依然成立。
  - 口径范围：结论限定在这三个用例、这份基准脚本上（单张固定种子合成图、单线程 CPU 推理），**不是**"任意输入都逐字节一致"的普遍声明。同一镜像连续重跑 3 次 sha256 均稳定，说明该结果不是单次偶然。论文正文仍不得写 bitwise/逐字节——那条禁令针对的是训练/评测环境的证据，本条只用于判断升级是否改变本服务的推理结果。
- **torch 2.6.0 镜像内跑全套测试：116 passed, 1 skipped**（镜像为 slim 版不含 git，需先装 git 才能通过 `test_env_snapshot_has_provenance`）。
- OSV 复扫：已知漏洞 **56 → 23 条**（torch 24 → 22，pillow 1 条无修复版本）。

### 未处理
- **torch 剩余 22 条**：多数需要 `torch.load` 加载**不可信** checkpoint（`weights_only=True` 在 ≤2.5.1 仍可被绕过的那条已随 2.6.0 修复）、或需本地访问、或调用本服务不使用的能力（`torch.ops.profiler`、`ctc_loss`、pt2 加载）。本服务只用 `torch.jit.load` 读取仓库自带的 TorchScript 权重，不接受用户上传模型。
- **pillow 13.0.0（1 条）**：OSV 未给出修复版本。

## [1.13.2] - 2026-12-22

**升级两个有已知漏洞的补丁级依赖**。用 OSV 扫描 `requirements.lock.txt` 时发现 56 条已知漏洞（filelock 30、torch 24、opentelemetry-api 1、pillow 1）。本条只处理**不参与推理计算**的两个包，torch 单独评估（见下）。

### Changed
- `filelock` 4.2.1 → **4.3.0**、opentelemetry-api 1.45.1 → **1.45.2**（`requirements.lock.txt`）。两者都不在推理路径上：filelock 是多进程训练用的文件锁，opentelemetry-api 是链路追踪接口，单进程推理服务运行时不调用它们。锁文件其余 30 个包的版本**逐个比对未变**，包数仍为 32。
- 升级理由：OSV 报告 filelock 4.2.1 有 30 条已知漏洞（修复版本 4.3.0 / 4.2.12），opentelemetry-api 1.45.1 有 1 条（修复版本 1.45.2）。**这两个包在论文、`FACTS.md` 与全部源码中都未被提及，升级不涉及论文中的任何表述。**

### 复验
- OSV 复扫：已知漏洞 **56 → 25 条**（filelock 30 → 0、opentelemetry-api 1 → 0；剩余为 torch 24 条、pillow 1 条）。
- 镜像构建成功；容器内实测 `filelock 4.3.0` / `opentelemetry-api 1.45.2` / `torch 2.4.1+cpu`（未变）；`/api/health` 三引擎均为 `ml`；推理 200（`engine=ml`）；1.96 MP 输入 413；`/docs` 404；安全响应头齐全。
- 本地全套测试：**116 passed, 1 skipped**。

### 未处理（需要单独评估）
- **torch 2.4.1+cpu（24 条）**：升级到 2.10.0 属跨 6 个版本，而 `paper/FACTS.md` 的跨版本一致性证据只覆盖 **2.10 ↔ 2.11**，无法外推，必须实测升级前后的推理输出。论文报告的数字本身不受影响——它们来自训练/评测环境 **torch 2.11+cu128/cu130（T4）**，与镜像内的 2.4.1+cpu 是两套环境；论文中"跨环境一致性只在 PyTorch 2.10/2.11 与 CPU/GPU 间验证过"这句限定声明在升级到 2.10.0 后依然成立。
- **pillow 13.0.0（1 条）**：OSV 未给出修复版本，无可升级目标。

## [1.13.1] - 2026-12-22

**依赖锁定与镜像构建修复**。起因是复查上一轮的镜像构建失败：原以为与代码改动无关，实测后确认根因在锁定文件本身，并且顺带发现锁文件里锁了一整棵用不到的依赖树。下面每一条都有实测数据。

### Fixed
- **镜像构建会被 PyTorch 索引拖到慢域名**（`requirements.lock.txt`、`Dockerfile`）。锁文件里的 `--extra-index-url https://download.pytorch.org/whl/cpu` 并不是 torch 专用索引：它**镜像了整个 PyPI**，且页面里的链接全部指向 `files.pythonhosted.org`（实测 `https://download.pytorch.org/whl/cpu/mpmath/` 返回 88 个链接，全是该域名）。pip 在多索引下会合并候选，于是**每一个普通包**都从那个域名拉取。实测对比：

  | 路径 | 速度 |
  |---|---|
  | 腾讯 PyPI 镜像（宿主机 curl / Python / 容器内 Python） | 11.2 / 8.7 / 8.1 MB/s |
  | pip + 双索引（容器内） | **11 kB/s**，读超时 |

  原构建在 `pip install --upgrade pip` 这一步（走官方 PyPI）就超时失败，**根本没开始装项目依赖**。现改为：锁文件不再写入任何索引行（`--no-emit-index-url`）；`Dockerfile` 与 CI 先用 `--no-deps` + 单一 PyTorch 索引只装 `torch`/`torchvision`（实测该路径只从 `download-r2.pytorch.org` 取这两个 wheel，完全不碰 `files.pythonhosted.org`），其余依赖再从锁文件安装——此时 pip 因版本已满足而跳过 torch。`PIP_INDEX_URL` 改为构建参数，可覆盖为任意镜像。**实测：同一网络下构建由超时失败变为 1 分 31 秒成功。**
- **锁文件锁了 27 个运行时用不到的包**（`requirements.lock.txt`）。`gradio` 及其整棵依赖树（`pandas`、`huggingface-hub`、`httpx`/`httpx2`、`opentelemetry`、`pydub`、`typer`、`rich` 等）只出现在锁文件自己里，`requirements.txt` 与全部源码都未引用——锁文件是从某个含 gradio 的旧版输入文件生成后没再重新编译。现由新的 `requirements-serve.txt` 重新 `pip-compile` 生成：**59 → 32 个包，移除 27 个，新增 0 个，其余包版本逐个比对完全未变**。镜像 **1.27 GB → 1.16 GB**。
- **开发锁文件漏了 `pytest-cov`**（`requirements-dev.lock.txt`）。`requirements-dev.txt` 明确要求 `pytest-cov>=5`，但锁文件里既没有 `pytest-cov` 也没有 `coverage`，CI 只能另外裸装一个版本来兜底。重新生成后两者都在锁内（`pytest-cov==7.1.0`、`coverage[toml]==7.18.0`），与 CI 原先单独安装的版本一致。

### Added
- `requirements-serve.txt`：`requirements.txt` + 固定 CPU 版 `torch`/`torchvision`，作为锁文件的输入。根 `requirements.txt` 故意不声明 torch（避免把 AutoDL/Colab 预装的 CUDA 版降级），镜像与 CI 需要一个确定的 CPU 版，因此单独一个输入文件；文件内注明了重新生成锁文件的完整命令与 `--no-emit-index-url` 的原因。

### Changed
- `CONTRIBUTING.md` 的安装步骤改为两步（与 Dockerfile、CI 一致），测试数由 101 更正为 **116 passed, 1 skipped**。
- CI 三个 job（`test` / `audit` / `paper`）同步改为先装 torch 再装锁文件；`pip-audit` 在命令行显式传入 PyTorch 索引（锁文件里不再有索引行）。
- `deploy/streamlit/requirements.txt` 的注释更正：原文称根锁文件"pulls the CUDA-capable torch"，与事实不符——根锁文件一直固定的是 CPU 版 `torch==2.4.1+cpu`。

### 复验
- 镜像构建成功（1 分 31 秒），容器内 `/api/health` 三个引擎均为 `ml`，`pip list` 中 gradio/pandas/huggingface 包数为 **0**，torch 2.4.1+cpu / fastapi 0.142.2 / numpy 2.4.6 / pillow 13.0.0 与改动前一致。
- 上一轮的全部安全行为在新镜像内逐项复验通过：推理 200（`engine=ml`）、1.96 MP 输入 413、限速 1 MB/s 上传 20 MB 在 **10.06 s** 返回 413 且实际只发送 10.55 MB、`/docs`·`/redoc`·`/openapi.json` 均 404、四个安全响应头齐全、任意 Origin 不返回 `Access-Control-Allow-Origin`。
- 本地全套测试：**116 passed, 1 skipped**。

## [1.13.0] - 2026-12-20

**对外服务的安全加固**。起因是一次针对性审计：实际启动服务并做攻击性测试（并发压测、超大上传、伪造请求头），而不只是读代码。下面每一条都有实测数据，修复后同样实测复验。

### Fixed
- **内存放大 DoS：16.8 KB 的上传可换来 2.2 GB 内存**（`serve/app.py`）。像素上限按**输入**像素数算（`MAX_INPUT_PIXELS = 4_000_000`），但 SRResNet 的上采样层在 `lr×4` 分辨率上产生 1024 通道激活，PixelShuffle 之后又是 64 通道的全分辨率张量，各约 1 GB。实测（单请求，CPU）：

  | 输入 | 文件大小 | 进程 RSS 增量 | 耗时 |
  |---|---|---|---|
  | 2000×2000（4 MP）SR ×4 | 16.8 KB | **+2242 MB** | 8.3 s |
  | 2000×2000（4 MP）SR ×2 | 16.8 KB | **+2289 MB** | 14.9 s |
  | 2000×2000（4 MP）低光 | 小 | **+1585 MB** | 3.4 s |

  放大倍数约 **13 万倍**。×2 与 ×4 峰值几乎相同，因为 ×4 上采样卷积多出来的通道数正好被它更小的空间网格抵消。**公开的 Streamlit 入口反而一直是安全的**（`MAX_INPUT_PIXELS = 1_200_000`，超限先等比缩小），两处口径不一致，FastAPI 这边漏了。现改为 **1.2 MP**，与 Streamlit 对齐——按实测约 512 B/像素（SR）/ 400 B/像素（低光）计，单请求峰值压到 600 MB 以内。
- **并发推理让内存峰值线性叠加**（`serve/app.py`）。`run_in_threadpool` 用 anyio 默认线程池（40 线程），没有并发信号量。实测两个并发 4 MP SR ×4 请求达 **+4272 MB**，恰为单请求的 2 倍；限流挡不住——单 IP 令牌桶有 30 个令牌，足够一次性发起 30 个并发。现加 `MAX_CONCURRENT_INFERENCE`（默认 **1**）。默认值取 1 而非 2 是实测结论：torch 单次推理已占满全部核，并发只会互相抢线程——4 个 1.2 MP 请求在 limit=1 时总耗时 7.5 s、峰值 +931 MB，limit=2 时反而 9.1 s、+1560 MB，**串行既更快也更省**。等待有 `INFERENCE_QUEUE_TIMEOUT`（默认 30 s）兜底，超时返回 503 而不是无限期占着连接。
- **体积上限在 handler 里检查为时已晚**（`serve/app.py`）。`image: UploadFile = File(...)` 让 FastAPI 在 handler 执行**之前**就解析完 multipart 并落盘，所以 handler 里的 Content-Length 检查根本不是"提前拒绝"：实测 40 MB chunked 上传（无 Content-Length）被**完整写入** `/tmp` 临时文件（进程 fd 显示 41.9 MB）之后才返回 413。现改为 ASGI 中间件包装 `receive`，边读边计数，超限立刻中断流并直接发出 413。实测复验：落盘量 **41.9 MB → 10.4 MB**，耗时 3.5 s → 1.6 s。
  - 中间件**自己发 413 而非抛异常**：从 `receive` 抛出的异常会被 Starlette 的 multipart 解析器吞掉，统一报成 400 `There was an error parsing the body`（实测），客户端看不到真实原因。
  - **中间件顺序是陷阱**：`add_middleware` 是**前插**，最后注册的在最外层。用 `@app.middleware("http")` 加安全响应头会装上 Starlette 的 `BaseHTTPMiddleware`，它会先缓冲整个请求体——若它位于体积限制之外，上限就形同虚设（实测表现为返回 400 而非 413）。因此两个中间件都写成原生 ASGI，并新增测试直接断言栈顺序。
- **CORS 默认 `*`**（`serve/app.py`）。服务无认证、无用户数据，开放 CORS 不构成数据泄露，但任何网站都能用 JS 把这台机器当免费算力。默认值太容易漏配。现改为**默认不启用 CORS**；Next.js 前端本来就不需要它（`NEXT_PUBLIC_API_URL` 未设时走同源 `/api/*`，由 `next.config.mjs` 代理）。需要浏览器直连时显式设 `ALLOWED_ORIGINS`。同时 `allow_headers` 由 `["*"]` 收窄为 `["Content-Type", "Accept"]`。
- **加载权重会执行其中的任意代码**（`scripts/protocol_matrix.py`、`scripts/verify_batch.py`）。两处 `torch.load(..., weights_only=False)` 显式关掉了安全加载。`.pth` 是 pickle，反序列化不可信文件即执行任意代码。实测对比：`weights_only=False` 加载含 `__reduce__` payload 的 checkpoint **确实执行了命令**，`weights_only=True` 则以 `UnpicklingError` 拒绝。现均改为 `weights_only=True`，并验证仓库内全部 checkpoint（`models/*_best.pth`）在受限反序列化器下仍可正常加载。

### Added
- 新增 15 项回归测试（`tests/test_api_guards.py`），全部**直接驱动生产代码**，不复制逻辑：像素上限必须与 Streamlit 一致、4 MP 图必须在推理前被拒、推理必须串行、排队不得阻塞事件循环、队列超时必须 503、体积超限必须在流式阶段中止、**流式限制必须真正装进 app 栈**（直接驱动中间件类的测试在中间件未注册时依然全绿，故补了走完整栈的版本）、中间件顺序不得被缓冲型中间件包住、文档端点默认关闭、默认不允许跨域、安全响应头齐全、两个加载器不得关闭安全反序列化、真实 checkpoint 必须能在受限反序列化器下加载。
- **变异测试**：逐项故意破坏生产代码，确认测试能检出。9 项变异全部被抓住（像素上限改回 4 MP、信号量挪回协程、CORS 改回 `*`、文档端点默认开启、去掉安全头、移除流式中间件注册、中间件改回抛异常、`weights_only` 改回 `False`、安全头改回 `BaseHTTPMiddleware`）。其中两项最初**没被抓住**，据此补了测试——`TestClient` 每次请求新建事件循环，因此"排队阻塞事件循环"的测试必须用 context-managed client 才能看到缺陷。
- 新增环境变量 `MAX_CONCURRENT_INFERENCE`、`INFERENCE_QUEUE_TIMEOUT`、`ENABLE_API_DOCS`；`docs/API.md` 与 `DEPLOY.md` 的环境变量表、错误码表同步更新（含新增的 503）。
- 安全响应头：`X-Content-Type-Options: nosniff`、`X-Frame-Options: DENY`、`Referrer-Policy: no-referrer`、`Content-Security-Policy: default-src 'none'; frame-ancestors 'none'`。
- `deploy/streamlit/.streamlit/config.toml` 补 `[server] maxUploadSize = 10`（MB）。此前只有 theme 段，Streamlit 默认允许 200 MB，而应用在推理前本就会缩到 1.2 MP。
- 测试总数由 101 增至 **116 passed, 1 skipped**。

### Changed
- `/docs`、`/redoc`、`/openapi.json` **默认关闭**（`ENABLE_API_DOCS=1` 开启）。它们会公开全部路由、入参与错误形状，公网部署时等于免费提供接口清单；`docs/API.md` 是手写参考，不依赖这些端点。
- CI 的工具链改为锁定版本：`pip==26.0.1`、`pytest-cov==7.1.0`、`pip-audit==2.10.1`。此前 `pip install --upgrade pip` 与裸 `pip install pytest-cov` 都解析为当天最新版，一次 PyPI 上传就能改变 CI 实际执行的代码，连带改变覆盖率门槛的含义。
- 覆盖率 87%，`serve/app.py` 单文件 88%；Ruff F 类 0 项，全量告警 163 项（与改动前一致，未新增）。

## [1.12.2] - 2026-11-11

**训练侧数据管道的两处静默缺陷修复**。两处都不报错、不告警，只是让验证数字悄悄失真；均经复现确认，并补了回归测试。

### Fixed
- **SR 验证的中心裁剪会读出图像边界之外**（`train/datasets.py`）：验证分支直接 `TF.crop` 到 `crop_size`，没有先检查图够不够大。`TF.crop` 对越界的框不报错，而是**用纯黑填满**。实测：一张 64×64 的验证图裁成 96×96 后，**55.6% 的像素是填充的黑边**——验证 PSNR 是在一张"大部分是黑"的图上量的，数字完全不对，且没有任何症状。训练分支本来就有"图太小先 resize"的保护，低光分支也有，只有 SR 验证分支漏了。现补上同样的保护（等比缩放，长宽比不变），且只影响小于 patch 的图：100 张真实 DIV2K 验证图逐像素比对，**新旧结果完全一致**，已发布数字零影响。
- **低光验证遇到非 8 倍数尺寸的图会直接崩溃**（`train/train.py`）：低光验证按设计保留图像**原生尺寸**（`full_native` 口径，须与独立评测脚本 `scripts/eval_baseline.py` 量的是同一批像素），而 U-Net 的编码器把分辨率减半 3 次，跳连要求两侧都是 **8 的倍数**。原生尺寸不是 8 的倍数时，前向直接抛 `RuntimeError: Sizes of tensors must match`。LOL-v1 是 400×600，恰好是 8 的倍数，所以**已发布数字从未受影响**——但换任何别的数据集，第一个验证 epoch 就崩。现在把输入反射 padding 到 8 的倍数、输出裁回原尺寸，指标仍在原始像素上量。对 8 倍数尺寸，padding 宽度为 0，实测**新旧输出逐位相同**。
  - **口径说明（重要）**：训练侧现在 pad 到 **8**（网络实际需要的倍数），而服务端与 Streamlit 的 `_pad_to_multiple` pad 到 **32**（沿用全项目既有的整数）。二者对**同一张图**给出的输出并不相同——实测 400×600 图（发布权重）上 mean\|diff\| = 0.002、PSNR(pad8, pad32) = 40.3 dB（换权重/换图约 39 dB），即约 0.03–0.1 dB 的数值漂移。因此"训练侧验证值"与"服务端/独立评测脚本的输出"并非逐位相同，跨脚本核对时须按此容差理解。此前这里写的是"三条路径就此一致"，**该说法不成立，已删除**。已发布数字不受影响：LOL-v1 的 400×600 是 8 的倍数，pad8 宽度为 0，与修复前完全相同。
  - padding 逻辑已从调用方抽到 `models.pad_to_align` / `models.forward_lowlight`（**训练验证循环、`scripts/protocol_matrix.py` 共用同一个实现**），避免各写一份再次漂移。
- **`scripts/protocol_matrix.py --align` 的默认值让低光任务必崩**（`scripts/protocol_matrix.py`）：该参数默认值是 `1`，而帮助文本里写着 "U-Net=8"。低光 U-Net 把分辨率减半 3 次，跳连要求两侧是 8 的倍数，因此**不带 `--align 8` 跑低光协议矩阵（本脚本存在的理由）必然抛 `RuntimeError: Sizes of tensors must match`**。LOL-v1 是 400×600，恰好是 8 的倍数，所以这个坑只在别的数据集上现形。现在默认值改为按任务自动取：低光 8、SR 1（conv + pixel shuffle 无对齐约束），显式传 `--align` 仍然生效。
- **`scripts/protocol_matrix.py` 的反射 padding 没有 replicate 兜底**（`scripts/protocol_matrix.py`）：反射 padding 要求 pad 宽度**窄于**被 pad 的那条边，因此边长小于对齐倍数时必然抛 `Padding size should be less than the corresponding input dimension`。现在统一走 `models.pad_to_align`，与训练侧同一实现、同样带 replicate 兜底。SR 分支的 padding 行为经逐项比对与改动前完全一致（96×96 / 100×100 / 97×95 / 64×64 / 300×200 五种尺寸，新旧输出逐位相同）。
- 顺带订正了注释里一处**事实错误**：多处写着 U-Net"按 32 下采样 5 次"，实测是**按 2 下采样 3 次（倍数 8）**。新增 `models.LOWLIGHT_ALIGN = 8` 作为唯一事实来源；训练 patch 仍要求 32 的倍数（那是全项目通用的整数，32 本身也是 8 的倍数），服务端与 Streamlit 仍 pad 到 32，行为不变。

### Added
- 新增 5 项回归测试（`train/tests/test_correctness.py`）：SR 验证裁剪不得含黑边填充、SR 验证裁剪对"够大的图"必须与旧路径逐像素一致、低光验证前向必须能处理非 8 倍数尺寸、低光验证在 8 倍数尺寸下必须与旧路径逐位一致、低光验证前向必须能处理比倍数还小的图（反射 padding 要求 pad 窄于被 pad 的边，故在极小图上退回 replicate 模式）。在修复前的代码上，前两项会失败；修复后全部通过。
- **教训（来自一次独立复核）**：这批低光测试最初是**在测试文件里自己复刻了一遍 padding 逻辑**，从不调用生产代码——于是把生产代码里的修复整个删掉，这几项测试依然全绿。**带着自己那份逻辑副本的测试，测不出生产代码的回归。**现已改为直接调用 `models.forward_lowlight` / `models.pad_to_align`，并用变异测试验证：删掉生产代码里的 padding → 测试失败；把 padding 宽度改成 32 → "已发布数字不变"这条断言失败。另有一项原本是**恒真断言**（拿同一个表达式的两次调用互比），已改为与**修复前**的 `model(x)` 比对。
- 新增 2 项回归测试（`train/tests/test_protocol.py`）：`scripts/protocol_matrix.py --align` 必须按任务取默认值（低光 U-Net 用 8，SR 用 1），且低光 paired 前向必须能处理非 8 倍数尺寸。
- 新增 5 项回归测试（第二轮独立复核后补上）：
  - `train/train.py` 的验证循环改用可导入的 `validation_forward(...)`，测试直接调用它——**这正是崩溃现场所在的调用点**。第一轮只测了 helper，变异测试证实把 `train.py` 里的调用改回 `model(lr)` 仍然全绿；现在有测试断言训练循环确实走这条路径，且 `validation_forward` 确实把低光任务交给 `forward_lowlight`。
  - 服务端与 Streamlit 的 `_pad_to_multiple` 必须逐语句一致（用 AST 比对可执行语句，忽略 docstring），且填充必须是**镜像而非纯色**。这两个部署目标是各自独立的（Streamlit 独立部署，import 不到 `serve/`），无法共用模块，只能靠测试守住不漂移。
  - `pad_to_align` 对 8 的倍数必须是**零改动**（直接断言张量未被触碰）。
- 测试总数由 88 增至 **101 passed, 1 skipped**（`train/tests/` 80 项 + `tests/` 21 项）。

### Changed
- **测试不再依赖当前工作目录**：4 处按相对路径加载模块（`train/train.py`、`serve/model_loader.py`、`scripts/protocol_matrix.py`）改为按 `__file__` 推导的绝对路径。此前从仓库根之外运行 pytest 会有测试因"找不到文件"而失败——这与被测行为无关，是纯粹的路径脆弱点；现在从任何目录运行结果一致（101 passed）。
- **`scripts/protocol_matrix.py` 的 `sys.path` 改为基于脚本自身位置**，此前是 `os.path.abspath("train")`（相对 CWD 解析），导致从其他目录直接运行该脚本必然 `ModuleNotFoundError`。
- 清理一批确认无害的死代码：4 处未使用的局部变量、10 处未使用的 import、1 处恒等条件（`None if model is None else None`）、3 处解包即弃的变量。未使用的变量中，**两处本意未落地，已改为真正生效**：`build_public_release.py` 的每 job 文件计数原先算了却没写进 README，现已写出；`make_graphical_abstract.py` 的样本量 `n` 原先与标题里硬编码的 "63" 各写一份，现改为由 `n` 生成标题，两处不再可能失同步。
- `scripts/make_figure1.py` 删除未使用的 `base_label`：已发布图的图例是通用文案 "same-protocol baseline"，而预印本 PDF 不可更改，故**不动图**，只删死变量。复验：重新生成的 PNG 与仓库版本**逐字节一致**，PDF 仅 8 字节不同且全部是 `CreationDate` 时间戳。
- `scripts/make_graphical_abstract.py` 同样由 `n` 生成标题后，复验 PNG/JPG **逐字节一致**，PDF 差异仅为时间戳。
- `Dockerfile` 补注说明 `COPY train/` 的保留理由：实测 `serve/` 运行时**不导入 `train/`**（只依赖 fastapi/torch/torchvision/numpy/PIL 与标准库），这一层拷贝并非服务所需，保留它是为了能在容器内跑 `train/export.py` 导出新权重，成本约 600 KB。

## [1.12.1] - 2026-11-11

**服务层守卫加固：三处经复现确认的缺陷修复**。

### Fixed
- **限流器可被客户端自己关掉**（`serve/app.py`）：`_client_ip()` 无条件信任请求头 `X-Forwarded-For`，而这个头客户端可以随便填。实测：同一 IP 连发 40 次得到 30×200 + 10×429；把 `X-Forwarded-For` 每次换一个新值，同样 40 次**全部 200**，限流形同虚设。现在只在对端属于 `TRUSTED_PROXY_IPS`（新增，默认空）时才采信该头，否则一律用 socket 对端地址。附带修掉桶字典无界增长：闲置桶会被清理，且总量有上限。
- **上传体积上限是在整个 body 收完之后才检查的**（`serve/app.py`）：`await image.read()` 先把请求体读进内存，`MAX_UPLOAD_BYTES` 的判断在其后，等于只拦住了"解码"没拦住"下载"。现在在读之前先看 `Content-Length`，超标直接 413；读完后的字节数检查保留，作为 chunked 上传的兜底。
- **纯白图在经典基线里除零**（`serve/classical.py`、`deploy/streamlit/streamlit_app.py`）：gamma 公式 `log(0.5)/log(mean_lum)` 在 `mean_lum == 1.0`（整张纯白）时分母为 `log(1.0) == 0`，产生 `-inf`，再被 `clip` 变成 **0.3**——与"亮图不变暗"的本意正好相反，同时每次白图上传都抛 `RuntimeWarning: divide by zero`。改为：`mean_lum >= 0.5` 时直接取 `gamma = 1.0`。该分支与原先 `clip` 的结果完全等价（`mean_lum ≥ 0.5` 时 clip 本就返回 1.0），因此输出像素不变。
- 新增 `tests/test_api_guards.py`（7 项）把这三处钉死：在修复前的代码上跑，4 项会失败；在修复后全部通过。测试数因此由 81 增至 88。

### Changed
- `DEPLOY.md` 补上此前完全没有文档的服务端环境变量表：`ALLOWED_ORIGINS`、`MAX_UPLOAD_BYTES`、`MAX_INPUT_PIXELS`、`RATE_LIMIT_CAPACITY`、`RATE_LIMIT_REFILL_PER_SEC`、新增的 `RATE_LIMIT_BUCKET_IDLE_SECONDS` 与 `TRUSTED_PROXY_IPS`，并写明反向代理场景下必须配置后者的原因。
- 两份 README、`CONTRIBUTING.md`、`REPORT.md` 的测试数由 81 同步为 88。预印本正文里的 "81 tests" 是发布时的快照，未作改动（已发布的 PDF 不可更改），README 中已注明差异来由。

## [1.12.0] - 2026-11-05

**预印本正式发布，DOI 上线**。

### Added
- 预印本已由 Preprints.org 发布（2026-11-05），DOI **10.20944/preprints202611.0550.v1**。
- 新增 `preprint/published/preprints202611.0550.v1.pdf`——平台排版后的正式发布版（15 页 A4，每页页脚带 DOI 与 "NOT PEER-REVIEWED"）。`preprint/submission/` 仍保留我们提交的原始版（12 页），二者正文一致，差异仅来自平台排版。

### Changed
- 两份 README 全文重写：顺序改为「一句话定位 → 核心亮点 → 效果预览 → 评测结果 → 快速开始 → 项目结构 → 技术栈 → 测试 → 常见问题 → 论文与引用 → 更新日志」，首屏收为横幅 + 徽章 + 三行摘要；展示图由六张并排改为「两张分栏 + 一张实况 + 三张折叠」；目录树补上 `models/`（训练检查点目录，原树漏列）；删除 Roadmap 段（内容为内部计划口吻）。
- 两份 README 的「论文与预印本」章节：状态改为**已发布**，加入 DOI 徽章、DOI 链接与 BibTeX 引用格式；文件路径区分 `published/`（正式版）与 `submission/`（投稿版）。
- Streamlit 侧边栏「论文」区块（中英双语）：把"已投稿"改为"已于 2026-11-05 发布"，并直接给出 **DOI 链接**（此前只能链到 GitHub）。
- `CITATION.cff`：版本升至 1.12.0；新增 `preferred-citation` 指向该论文（含 DOI、期刊名 `Preprints`、年份月份），学术引用可直接取用。

### Fixed
- **三处文档仍写「39 项测试」**：`REPORT.md`、`CONTRIBUTING.md`、`requirements.txt` 的注释与正文均停留在旧计数，与实测 **81 passed + 1 skipped**（1 个浏览器 E2E 模块按需运行）不符，已统一。
- **`REPORT.md` 的算力描述漏了一套设备**：原文只写"租用 RTX 4090 数天"，漏掉 Kaggle 免费 T4 上的 15 次种子训练与 105 次评估；已按实测补为「4090 上三个槽位各重训一次（200 epoch / batch 16），逐槽位比全图数字择优；T4 上跑种子矩阵」。
- **`REPORT.md` 的身份自述与论文不一致**：原文自称 "I'm a student"，与论文作者栏的 `Independent Researcher` 口径冲突，改为 `I work on this alone, without institutional compute`。
- **算力台账的训练量与实际不符**：`results/compute_ledger.md` 头部写"1 700 个 epoch / 13.5 h 净训练"，但同一文件的分批表（A 5×100、B 3×200、C 2×200、D 5×200）与 15 份 `train_log_*.csv` 的末轮 epoch 都指向 **2 500 个 epoch**，净时长按分批表相加为 **15.36 h**（A 4.46 + B 5.65 + C 3.65 + D 1.60）。头部数字与自己的表、与训练日志三方不一致（少算了部分批次），已按后两者订正；两份 README 中引用的同一数字同步改为 2 500。

## [1.11.3] - 2026-11-04

**文档准确性修复（README + Streamlit）**。

### Fixed
- 中文 README「常见问题」里 SR×4 仍残留被撤回的旧结论（"观感略柔、归因于感知损失"），与已更正的展示段落及英文 FAQ 直接矛盾——已按英文 FAQ 校正：模型并不更柔（1.92 vs 1.45，9/9 更锐），且感知损失并非 PSNR 提升的原因（开/关 `--perceptual` 仅差 0.01 dB）。
- 两份 README 的"预期测试数"过期：`39 passed, 1 skipped`（27+9+3）与实测收集的 **81 passed, 1 skipped**（69 训练单元测试 + 9 API 冒烟 + 3 真实权重集成）不符，已更正。
- 两份 README 底部"近期变更"摘要停留在 1.11.0，补齐 1.11.1 / 1.11.2。
- 两份 README「代价」段落的算力数据过期（29 次 / 26.4h / GPU 19.1h / 9 次失败），对齐权威台账 `results/compute_ledger.md`（**34 次内核运行 / 29.05h / GPU 21.72h / CPU 7.33h / 11 次失败 6.84h**）。
- 种子方差表低光行标签由"SRCNN"更正为"U-Net"（架构实为 U-Net，已核对权重 state_dict 的 `enc1/enc2` 结构确认）。
- CI 描述由"三个作业"更正为"四个作业"（补上论文作业）。

### Changed (Streamlit)
- 侧栏训练出处措辞去除易混淆的"三次训练"计数（改为"从零自训 · best-of-N"），避免与"15 次训练（3 任务 × 5 种子）"混淆。
- 上传区新增隐私说明：图片在服务器内存中处理、不被保存。

## [1.11.2] - 2026-11-04

**Streamlit 在线 Demo 增补「关于本项目」精炼叙事**。

### Added
- 侧边栏新增可折叠的「ℹ️ 关于本项目 / About this project」区块（中英双语，默认收起），用普通人能读懂的语言讲清：项目是什么（从零训练的轻量图像复原工具）、核心观点（评测协议即结论）、具体做了什么（从零训练 + 5 种子稳健性 + 多协议矩阵 + 全程可复现）、意义。避免堆砌论文/GitHub 代码，降低非专业访客的理解门槛。

## [1.11.1] - 2026-11-04

**README 数据校正 + Streamlit 在线 Demo 增补论文入口**。

### Fixed
- `README.zh-CN.md` 的 SR×4 观感段落仍残留被撤回的旧结论（"更柔/更灰，1.39 vs 1.45"）。已与英文版同步为已更正表述：模型**并不更柔**，梯度均值 **1.92 vs 1.45**，反而更锐；早期相反说法两半均错。

### Added
- Streamlit 在线 Demo 侧边栏新增「📄 论文」区块（中英双语）：注明论文标题、已投稿 Preprints.org（独立研究者），并链接 GitHub 仓库（含 `preprint/` 预印本目录）。推送后 Streamlit Cloud 自动重新部署。

## [1.11.0] - 2026-11-04

**作者改为独立研究者 + 论文提交 Preprints.org + 仓库整理收尾**。

### Changed
- 作者归属由「河南财经政法大学」改为 **Independent Researcher（独立研究者，无机构归属）**：`paper/main.tex` 作者块、`CITATION.cff`、`preprint/README.md`、`paper/PREPRINT_SUBMISSION.md` 及追踪文档同步。`ElijahZhao` 为别名，姓名以 ORCID 记录（Yulin Zhao）为准。
- 论文已上传提交至 Preprints.org（稿件类型 Article，CC BY 4.0，学科分类 Computer Science and Mathematics → Artificial Intelligence and Machine Learning），等待平台初审。

### Removed
- 三个纯过程文档 `paper/OUTLINE.md`、`paper/MATERIALS.md`、`paper/PREPRINT_SUBMISSION.md` 从仓库移除，已存入系统内置资料库归档（构建/CI 依赖的 `paper/FACTS.md` 保留）。
- 删除未跟踪缓存与构建产物：`.cache/`、`.pytest_cache/`、`.playwright-cli/`、`.coverage`、`dist/`。

### Changed (docs)
- `README.md` / `README.zh-CN.md`：新增「论文与预印本」章节，反映独立研究者身份与预印本投稿状态；变更记录同步到最新版本号。
- `CITATION.cff`：版本对齐至 1.11.0。

## [1.10.0] - 2026-11-04

**参考文献有效性全量外部核验 + Preprints.org 合规补漏 + 预印本文件归档**。

### Added

- `scripts/check_references.py`：参考文献有效性审计，**83 项检查**——24 条 arXiv 逐条经 API 抓取比对标题与年份、abs 页可达性；2 条 DOI 在 Crossref 确认已注册且注册标题/年份吻合、`doi.org` content-negotiation 可提供元数据；1 条 JMLR 条目落地页可达；`\cite` 键与 `refs.bib` **双向闭合**（无悬空引用、无未引用条目）。**已接入 CI**（`.github/workflows/ci.yml` 新增两步）。
- `preprint/`：GitHub 上专设的预印本目录。`submission/` 存放要上传的 3 个文件（`manuscript.pdf` / `preprints_submission.zip` / `graphical_abstract.jpg`），`archive/` 留作带 DOI 的版本归档；`README.md` 写清"哪些文件要下载、哪些要提交"与全部表单字段的逐字稿。
- CI 新增 `Rebuild refs.bib from the arXiv API and check it agrees`：`refs.bib` 由脚本生成而非手写，重建后必须逐位一致。
- `scripts/make_submission_package.py`：新增投稿包与 `preprint/submission/` 副本的**逐条目内容比对**（不比对字节——zip 每次重建都写入新时间戳，比字节会每次报假警），不一致即报错退出，防止"仓库里的"与"作者上传的"两份投稿包悄悄漂移。

### Fixed

- **E91（引用内容错误）**：原稿把 SEAL（Zhang et al., ICLR 2024）写成 "random-crop evaluation"。**该文全文没有 "crop" 一词**——它针对的是"从巨大降级空间随机抽样少量降级案例"（原文 §1、§5.3 给出 "−0.23 dB and 0.18 dB respectively, leading to contradictory conclusions"）。这是把 SEAL 与本项目自己的 P1（随机裁剪）混为一谈。正文 §2.2、Table 1（经 `make_table1.py`）、`MATERIALS` §4.1 三处同步改正。
- **E92（参考文献元数据）**：`build_refs_bib.py` 对所有 `@misc` 条目硬编码 `primaryClass = {cs.CV}`，而 HyperBench（2605.21671）主分类实为 `eess.IV`。脚本改为从 API 的 `<arxiv:primary_category>` 读取真实分类，不再假定。
- **E93（Preprints.org 合规）**：官方 Instructions 依 COPE 要求"AI 工具的使用应记入 Methods（或合适的替代部分）"，而原稿通篇无 AI 使用声明——本项目确实用了 LLM 助手写作与生成脚本，属必须申报而未申报。新增 `Use of AI-Assisted Tools` 声明节，如实写明 AI 助手用于写作与生成 `scripts/`，全部数字由脚本从 `results/` 原始产物产出并经不共享代码的独立复算校验，作者对全文负责。

### Changed

- **核验深度推进一层**：此前对文献的核验只到"标题/作者/venue"与"摘要"两级（E20、E51 两轮），**从未读过原文全文**。本轮逐条读原文（arXiv HTML 全文 / 摘要），核对了正文与 Table 1 里对每篇文献的具体断言：Keleş 的 **2.0719 dB**（原文 Table I）与 2.5068 dB 理论极限、HyperBench 的 **5→13 dB**、LOL 文献的 **1.48× 饱和度 / 14% 更暗 / pixel-identical 输入**、Bridging 的"部分度量与人类感知呈负相关"、CleanFID 的抗锯齿、Musgrave 的 "marginal at best"、Lucic 的 "no consistent advantage over the non-saturating GAN"、Bouthillier 与 Dodge 的方差/预算主张——除 SEAL 外全部无误。
- `scripts/build_refs_bib.py`：`primaryClass` 改为数据驱动（见 E92）。
- `paper/main.tex`：AI 声明放在声明区而非 §3——放进 §3 会把全宽浮动体 Table 3 推迟到其首次引用之后 3 页，超出 `check_layout.py` 的 2 页阈值；为此把 Table 1 的 SEAL 行压回等长，改动的是措辞而非信息量。
- `paper/PREPRINT_SUBMISSION.md`：新增第 10、11 项待办（引用审计、AI 声明）与 §4.1.1 记录本轮外部核验过程。

### Verification

- 论文编译 0 error / 0 undefined / 0 Overfull / 12 页；`check_layout.py` 全通过。
- 门禁全绿：`check_facts_structure`（E1–E93 连续升序）、`check_prose_against_tables`（58 个正文数字对 10 张表）、`check_manuscript_numbers`、`verify_public_release`（126/126 复现）、两层独立复算（`audit_independent` / `audit_per_image`）、`check_references`（83/83）。
- pytest **81 passed, 1 skipped**。
- 投稿包重建：15 项、60 KiB，隔离目录从零编译 12 页通过。

## [1.9.0] - 2026-11-03

**种子矩阵补齐 n=5**：三个任务各 5 次独立训练全部跑完，"种子方差有多大"从推测变成实测。

### Added

- `results/seeds/lowlight_unet/`：D 批（低光 SRCNN ×2，种子 42–46，200 轮）逐轮日志 + 配置 + 汇总。
- `results/seeds/generator_x4/s45/`、`s46/`：C 批补齐 generator ×4 的第 4、5 颗种子。
- `models/seeds/lowlight_unet/`：D 批 5 个 checkpoint（22 个 state_dict key，跨种子一致）。
- `results/seeds/README.md` 改写为三组 n=5 的完整版本，读数陷阱从四条增加到五条。

### Changed

- **generator ×4 的种子统计改口径**：n=3 时是 26.430 ± 0.027，补齐 45/46 后 n=5 是
  **26.422 ± 0.036**（区间重叠，未换结论，但论文必须写 n=5 的数）。
- **低光任务与两个 SR 任务在收敛性上不同**，新记为一个读数陷阱：
  SRCNN ×2 与 generator ×4 的 `best == final`（最后一轮就是 val 最优），
  而**低光 ×2 的 best 比 final 平均高 0.465 dB**（0.36–0.63 dB，best 落在 ep 38–110 之间飘），
  说明 200 轮时低光尚未收敛。headline 一律用 final-epoch 均值（18.032），
  `best`（18.510）只能当上界报——这是 `aggregate_seeds.py` 里写死的预注册规则。
- `README.md` / `README.zh-CN.md`：Results 段加入三行种子方差表与"决定数字的是协议标签，不是种子"的结论；算力代价更新为 29 次运行、26.4 h、1 700 个 epoch、15 次独立训练。
- `scripts/kernel_ledger.py`：`KNOWN` 白名单加入 `pixelforge-seed-matrix-d`。
- `archive_private/06-实验脚本与输出/kag-seed-matrix/monitor_kernel.py`：日志流断开后自动重连（原来一次抖动就退出，监控形同虚设）。

### Changed（协议层）

- C 批与 D 批**拆成两个内核并发跑**。起因是 Kaggle 只保留每个内核的**最新版本产物**，
  推新版会覆盖旧版——原本"跑完必须先下载、再推下一批"这条串行约束，
  正是把收工时间推到 22:00 的原因。拆开后两批产物目录互不覆盖，墙钟省约 2 h。
- 幂等软链、`BUDGET_H` 兜底等已有约束保持不变。

## [1.8.1] - 2026-11-03

**防遗漏的校验器**：把"跑完了但少下了文件"从靠人记变成靠机器卡。

### Added

- `scripts/verify_batch.py`：逐种子校验一批 Kaggle 产物是否完整——
  四件套（`train_log_*.csv` / `config_*.json` / `*_best.pth` / `stdout.log`）齐全且非空、
  `status.json` 每个种子字段齐全、CSV 轮数与配置一致、权重能 `torch.load`
  且 state_dict key 数跨种子一致、元信息里的 seed/tag 对得上、汇总文件已生成。
  任何一项不过就非零退出。

  为什么要有它：B 批当初下载时用 `--file-pattern '\.(csv|json)$'`，权重被静默排除；
  权重又不在 git 里——于是"下载成功"和"东西全在"是两件事。现在 A 批、B 批都已复验通过
  （SRCNN 6 个 key、generator 129 个 key，各种子一致）。

## [1.8.0] - 2026-11-03

**算力台账**：把每一次内核运行的耗时写进仓库，而不是留在记忆里。

### Added

- `scripts/kernel_ledger.py`：遍历 10 个内核的各个版本，拉 `kaggle kernels logs`（每条事件带相对内核启动的秒数，取最大值即墙钟时长）与 `kaggle kernels files`（产物创建时刻即版本起点），生成逐 run 台账。
  - **结局是人工判读，脚本不猜**：`VERDICTS` 表逐版本标注"这次在干什么 / 成没成"，缺项会以 `?` 标出而不是自动归类。
  - 日志缓存在 `.cache/kaggle-logs/`：Kaggle 对"正在运行的内核"的历史日志查询不稳定（同一内核并发查会返回空），缓存让重跑不依赖 API 的临时状态。
- `results/compute_ledger.md`：27 次已完成 run + 1 次进行中的逐次明细，含每一次失败的根因与修法、两个时长口径（内核墙钟 vs 训练净时长）、GPU/CPU 配额拆分。
- `results/compute_ledger.csv`、`results/kernel_runs.json`：逐 run 的机读数据与原始证据。

### Changed

- `README.md` / `README.zh-CN.md`：Results 段末尾加"这些数字的代价"——27 次运行、22.9 h 机器时间（GPU 15.5 h + CPU 7.3 h）、其中 6.8 h 烧在 9 次失败或作废的运行上、种子方差背后 1 100 个 epoch。
- `.gitignore`：忽略 `.cache/`（台账脚本的日志缓存，可重新拉取）。

### Fixed

- **资产复核发现的两处真缺口**（此前只在 Kaggle 上，现已下载归档）：对账 v1 的 6 份逐图 CSV（P3/P5/P6 两尺度）——它们是"锚点配错判 FAIL"那 3.23 h 的现场数据；低光分支冒烟 v3 的 config / 日志 / 权重——D 批参数的来源。
- 感知消融 on/off 两组权重经 md5 比对确认本地早已齐全（`8fc7b188…` / `d47ac809…`），此前按文件名比对属误报。

## [1.7.1] - 2026-11-03

协议矩阵对账收尾时发现的一件事：**旧 kernel 里"退化算子"那两个数据点是伪影，不是算子效应**。修的是表述与防线，不是数字——四个锚点（27.4977 / 32.4243 / 28.9371 / 33.8931）全部有效，逐位复现的结论不变。

### 发现

v1 kernel 把每个 LR 变体都过一遍 8-bit 容器：

```python
tv_aa = TF.to_pil_image(TF.resize(hr_t, size_tv, BICUBIC, antialias=True))
```

`to_pil_image` 会 clamp 到 [0,1]，而 bicubic 下采样在硬边缘必 overshoot（实测 −0.0129 ~ +1.0255）。于是 v1 记的 `P2_rgb_full_tv_aa` = 25.5482，比主仓同一算子的 27.5098 低 **1.96 dB**——差的是被截掉的 ringing，不是 AA 实现。

**只有 pil 档不受影响**（它本来就走 8-bit），所以 P1 的四个数干净、对账成立；而 P2/P3 两档不能用来论证"换算子影响多大"。干净的 AA 效应是主仓 **P5 28.95 → P6 25.21 = 3.73 dB**，两侧都不经 8-bit。

### Added

- `train/tests/test_degradation.py` 新增两条：`test_float_modes_keep_bicubic_overshoot`（float 档不得 clamp，且 clamp 的代价必须可测 > 0.01）、`test_pil_mode_is_inherently_8bit_and_that_is_declared`（pil 档夹紧是容器属性，且 `describe()` 必须写明 8-bit）。注释里直接写了这次事故的形状，防止将来"顺手 clamp 一下"。

### Changed

- `README.md` Results 段：把"算子有影响"改成一张三行表，分别给出 0.012 / 3.7 / 1.96 dB 三个量级，并说明第三行来自 8-bit 往返。原句只给了 0.012 与 3.7，读者容易以为"PIL 与 torchvision 几乎一样，所以算子名不重要"——恰好相反：同一个算子名，两种数制差 1.96 dB。

### 备注

`build_lr` 的 float 档本来就正确（不 clamp，与训练一致），本次没有改动实现，只补了防线与表述。

## [1.6.0] - 2026-11-02

把"数字来自 Kaggle kernel"这件事收回到仓库里（A 方案）。核心是两件此前只存在于 kernel 的东西：**统一的退化算子**和**协议矩阵驱动**。

**过程中推翻了一个写进台账的假设**，先说这条：原记录把"训练侧 `datasets.py` 与评测侧 `eval_baseline.py` 各有一套 LR 生成函数"当作训练/评测分布错配的风险。先量再判——两套实现在 4× 下采样的输出差 **max 0.006–0.014、mean 0.002**，是 8-bit 量化级（PIL 缩小时会按比例放大 support kernel，本身就是带抗锯齿的）。**重复代码是维护隐患，不是分布错配。** 真正会翻结果的是 `antialias` 开关：关掉它，同一批 ×4 权重从 22.66 掉到 19.35 dB，而 bicubic 基线跟着掉，**增益从 +0.57 dB 翻到 −1.19 dB**。这条才是必须进协议矩阵的维度。

### Added

- **`train/degradation.py`**：LR 构造的唯一实现，三档显式化：
  `tv_bicubic_aa`（训练默认）/ `tv_bicubic_noaa`（"没写清楚"的那一档）/ `pil_bicubic`（已发布评测数字的来源，8-bit 中间表示）。`build_lr`（tensor 进 tensor 出）与 `build_lr_pil`（PIL 进出，供 `eval_baseline`）共用同一实现，改一处不可能只影响一侧。
- **`scripts/protocol_matrix.py`**：P1–P6 协议矩阵，`--ckpt_dir` 可直接扫种子矩阵产出的 15 个 checkpoint。输出 `protocol_matrix.{json,csv}`、每个 (checkpoint, 协议) 一份 `per_image/*.csv`（逐图 PSNR/SSIM，审稿人可自行重算任何聚合），并打印同一 checkpoint 的协议跨度。
- **`train/tests/test_degradation.py`**（12 条）：训练算子逐元素等价、三档必须互不相同、`pil_bicubic` 落在 8-bit 网格、batch 不影响像素、PIL 入口与 tensor 入口同算子、尺寸向下取整到 1 px、未知档位报错。

### Changed

- **`datasets.py` 改调 `degradation.build_lr`**，不再内联 `TF.resize(..., antialias=True)`；`DEFAULT_MODE` 成为训练分布的唯一出处。**逐元素等价**由测试钉住——若不等价，仓库里所有 checkpoint 都是在代码已不再复现的分布上训出来的。
- **`scripts/eval_baseline.py` 新增 `--lr_mode`**，默认仍是 `pil_bicubic`。**默认刻意不改**：已发布表格全部由该算子产生，改默认等于让旧数字失效而不留痕。选了非默认档会打印"不可与已发布表格直接比较"。

### Verified

- `python -m train.tests.run_tests` **57/57**；`pytest train/tests tests` **79 项全绿**。
- 协议矩阵冒烟（合成 4 张 512×512、`sr_generator_scale4_best.pth`、CPU）：P1 29.155 / P2 28.882 / P3 28.835 / P4 28.831 / P5 30.015 / P6 27.754 dB，跨度 2.261 dB。合成图上绝对值无意义，但三个机制方向都对：**择优抬 0.27 dB、Y+shave 抬 1.18 dB、关抗锯齿掉 2.26 dB**。

## [1.5.0] - 2026-11-02

种子矩阵的汇总侧：5 个种子训完之后，**怎么把 5 个数变成一句话**。这一步此前不存在，而它正是论文里"误差棒"的出处。

### Added

- **`scripts/aggregate_seeds.py`**：扫描 `--tag seeds/s##` 产出的 `train_log_*.csv`（本地目录、或 Kaggle kernel 拉回的 `runs/<model>/s<seed>/`），按模型输出 `n / 均值 ± 样本标准差 / 95% CI / min–max`，可写 `--out` CSV 与 `--md` Markdown 表。
  - **CI 用 t 分布而非正态**：n=5 时 t=2.776，正态近似会把区间低估约 12%。
  - **标准差用 `ddof=1`**：5 个种子是样本，不是总体。
  - **主动校验而非静默平均**：CSV 头部 `seed=` 与目录名不一致、同一模型下种子重复、各 run 的 epoch 数不齐、种子数不足 `--expect-seeds`，全部打印为 `!` 告警而不是算进均值。
  - **口径写进输出**：训练内验证是中心裁剪 / per-image mean / 训练侧退化算子，不是全图 Y+shave 文献口径；主表由阶段 5 用 P1–P6 重评同一批 checkpoint，两者不得混用（这个项目已经为"两种聚合方式差 11.85 dB"付过一次代价）。
  - **best-of-N 只作上界**：每个 run 的 `best` 是 200 轮里按 `val_psnr` 挑的最大值，headline 用 final-epoch 均值，`best` 连同 min–max 一起给，标题即写明。

### Verified

- 合成 5 种子数据（单调上升曲线，best 应等于 final）：表出 `n=5`、均值 ± std、95% CI `[26.8030, 27.1170]`，与手算一致。
- 故障注入：把 `seed 42` 的 CSV 放进 `seeds/s43/` 目录 → 输出同时报 `directory says s43 but CSV header says seed=42` 与 `only 1 seed(s), expected 5`，且该 run 未被计入。

## [1.4.0] - 2026-11-02

可复现性硬化：把"跑两次结果不一样"的三个来源（种子写死、patch 大小藏在类默认值里、多次实验共用同一组文件名）变成显式参数并落盘记录。**默认行为不变**：不带新参数时输出路径、文件名、超参与 1.3.2 完全一致。

### Added

- **`train/train.py --seed`**（默认 42）：种子由模块常量改成参数。此前是 `SEED = 42` 常量，**无法从命令行覆盖**——这意味着"5 个种子的误差棒"在旧代码上做不出来，除非改源码，而改源码就改变了产出数字的那份代码。
- **`train/train.py --crop_size`**（默认按任务：SR 96 / 低光 128）：训练 patch 大小此前只存在于 `datasets.py` 的类默认值里，`get_dataloader` 从不传它。它同时决定训练分布与验证中心裁剪尺寸，却不出现在任何日志或参数里——两次"参数相同"的运行因此可以差在没有写下来的那一项上。
- **`train/train.py --tag`**：输出隔离到 `models/<tag>/` 与 `results/<tag>/`。种子矩阵 5 次运行的 task/model/scale 全同，没有 tag 就会互相覆盖，**活下来的那个看起来像一次完整实验**。
- **每次运行写 `results/[<tag>/]config_<task>_<model>_scale<n>.json`**：完整参数 + 解析后的关键协议项（训练随机裁 / 验证中心裁 / 逐图平均 / RGB 全图无 shave / `bicubic(antialias=True)`）+ 数据量 + 环境快照（git commit 与 dirty 标记、torch/torchvision/numpy/Pillow 版本、CUDA 与 cuDNN 版本、设备名、`pip freeze` 摘要哈希）。
- **`train/runenv.py`**：环境快照模块，供训练脚本与独立 CLI 复用，避免 `pip freeze` 逻辑写两遍。
- **`scripts/collect_env.py`**：独立环境转储（`--freeze` 可带完整 `pip freeze`），用于记录训练机、以及论文复现实验章。
- **`--no-determinism` / `--strict-determinism`**：默认钉住 `cudnn.deterministic=True` / `benchmark=False`；严格模式再加 `torch.use_deterministic_algorithms(True)`（可能在不具备确定性内核的算子处报错，故为可选）。
- **`train/tests/test_reproducibility.py`**（11 条）：同种子两次装载批次逐元素相等、不同种子必须不同、crop 参数透传、默认值单一来源、`--tag` 路径拼接、日志种子回读、CLI 默认值向后兼容、cuDNN 开关生效、环境快照字段齐全。

### Changed

- **日志头从 5 行扩到 14 行**：新增 `# seed=`、`# crop_size=`、`# batch_size=`、`# lr=`、`# epochs=`、`# tag=`、`# git_commit=<sha>[ (dirty)]`、`# torch=… cuda=… device=…`、`# config=<路径>`。CSV 消费方均按 `#` 前缀跳过注释，历史解析方式不受影响。
- **断点续训的身份校验加入 seed 与 crop**：此前只校验 task/model/scale，于是在 `--seed 43` 下续 `seed 42` 的断点会产出"既不是 42 也不是 43"的一次运行，而种子矩阵里它会冒充一个独立样本。
- **最优权重与断点现在携带 `seed` / `crop_size` / `tag` / `val_psnr` / `epoch`**：几个月后在磁盘上翻到一个 `.pth`，能追回它的实验条件，而不是"某次运行"。
- **`datasets.DEFAULT_CROP` 成为 patch 大小唯一来源**：类签名默认值、`get_dataloader`、`train.py` 的帮助文本都读它，三处不会再各说各话。

### Fixed

- **代码注释里"验证裁剪噪声 7.35 dB、噪声信号比 16:1"的错误说法**（`train/datasets.py` 与 `train/tests/test_correctness.py`）：7.35 dB 是**单张图 28 次重采样**的峰峰值，不是整个验证集；整集 200 次抽样实测峰峰值 **2.83 dB**（max 27.54 / mean 25.80 / σ 0.51），而训练本身的真实增益是 **+3.36 dB**（第 1–5 轮 → 196–200 轮），比值约 **0.8:1**，不是 16:1。真正把报告数字抬上去的是**事后择优**（best-of-200 单独贡献 +1.59 dB），不是单次评价噪声。原说法来自一次提交注释中的**未测量断言**，后被 200-seed 判决仿真推翻；注释已按实测改写。
- **跨种子覆盖保护**：`--seed 43` 不带 `--tag` 会静默截断 `seed 42` 的 CSV。现在检测到既有日志头里的种子不同即拒绝启动，并提示加 `--tag`；同种子重跑仍允许覆盖（那正是检验确定性的方式）。
- **`config_*.json` 的写入时机**：原实现先写 config 后校验断点身份，导致被拒绝的续训仍改写了 config，出现"日志说 seed=7、配置说 seed=8"。现在 config 写入移到校验之后。

### Verified

- **确定性验收**（本机 CPU，合成 4 张 72×72 图，SR/×2，crop 32，2 轮）：同 `--seed 7` 连跑两次（`--tag smoke/a`、`--tag smoke/b`），逐轮 `epoch/train_loss/val_psnr/val_ssim` 完全一致（0.4449 → 0.3375；7.58 → 7.65；0.1072 → 0.1472）。
- **保护逻辑**：不同种子写同一 tag → 拒绝并提示；`--auto-resume` 种子不符 → 拒绝并列出两侧 seed/crop；`--crop_size 30` 且 ×4 → 数据集按既有约束报错。
- **合法续训**：低光任务 1 轮 → `--auto-resume` 从第 2 轮续跑，日志追加而非截断（3 条数据行 + 1 行表头）。
- **测试**：`python -m train.tests.run_tests` 45/45 通过；`pytest train/tests` 55 项全绿。

> 未做（留待阶段 4）：种子矩阵的批量驱动脚本。本轮只保证"单次运行可固定、可隔离、可追溯"，重复 5 次并汇总误差棒是阶段 4 的事。

## [1.3.2] - 2026-11-02

新增文献口径评测协议（Y 通道 + 边缘裁剪），把"本仓数字折算出文献数字"从外推变成实测。**默认行为不变**：`eval_baseline.py` 不带 `--protocol` 时仍走 RGB 全通道，历史数字照旧复现。

### Added

- **`train/eval_protocol.py`**：`rgb_to_y`（BT.601 studio swing，`Y=(16+65.481R+128.553G+24.966B)/255`，等价 MATLAB `rgb2ycbcr`）、`shave`（每边裁 `border` px）、`psnr_y` / `ssim_y` / `evaluate_y`。SSIM 沿用 `metrics.ssim_per_image` 的高斯 11×11 / σ=1.5 窗（MATLAB `ssim` 默认），只在 Y 上算。
- **`scripts/eval_baseline.py --protocol {rgb,y,y_shave}`**：默认 `rgb`（行为与 1.3.1 完全一致）；`y_shave` 采用 `border=scale`（EDSR 惯例，×4 时等于 NTIRE 的固定 4px）；低光无倍率、误传 `y_shave` 直接报错而不是静默按 0 处理。
- **`train/tests/test_eval_protocol.py`**：10 条 golden test。解析型断言包括三原色 Y 值 81.481 / 144.553 / 40.966、灰度仿射权重和 219（这正是"Y 域误差 = 219/255 × RGB 常数偏移"的来源）、PSNR 解析式 `10log10(1/(c·d)²)`；结构性断言包括 shave 精确裁剪、只削边界损伤、越界裁剪显式报错、`psnr_y` 与产出 28.91/33.82 的内核实现**逐位相等**、批次划分不改变单图得分。

### Verified

- **同一批权重、同一 100 张 DIV2K valid、同一个 `eval_baseline.py`，只换 `--protocol`**（Kaggle T4，HEAD `be4aee8`，六个配置全跑，全部 delta = 0.00）：

  | 槽位 | RGB（本仓） | Y + shave（文献） | Δ |
  |---|---|---|---|
  | SR ×4 模型 | 27.47 / 0.7798 | **28.91 / 0.8026** | +1.44 |
  | SR ×4 bicubic | 26.69 / 0.7541 | 28.10 / 0.7762 | +1.41 |
  | SR ×2 模型 | 32.35 / 0.9165 | **33.82 / 0.9275** | +1.47 |
  | SR ×2 bicubic | 31.04 / 0.8935 | 32.43 / 0.9046 | +1.39 |
  | 低光模型 | 18.32 / 0.7457 | **20.59 / 0.8444** | +2.27 |
  | 低光不处理 | 7.77 / 0.1924 | 9.28 / 0.3928 | +1.51 |

- **第八轮的外推偏大 1 dB**：当时的估计是"RGB → Y+shave 约 2.4–2.8 dB"，同权重实测量为 1.44（×4）/ 1.47（×2）。**以实测列为准，外推值作废。**
- **增益几乎不随口径变化**（×4：≈+0.78 → +0.81 dB；×2：+1.31 → +1.39 dB），但**绝对值不能跨表搬运**——这正是需要两列并存、而不是换掉旧列的理由。
- 低光 Y 通道位移 2.27 dB 明显大于 SR 侧（1.44），与文献在低光基准上报告的 luma-vs-RGB 差值同向。

## [1.3.1] - 2026-11-02

文档事实修正：×2 权重的模型身份、方法页过时表格、评测口径表述。**不改任何代码行为**（前端文案除外）。

### Fixed

- **×2 模型身份全仓修正（SRCNN → SRResNet 生成器，17 处）**：`sr_generator_scale2.pt` 从来不是 SRCNN。铁证三条互相独立：① 权重结构实测含 `entry → res_blocks.0..7 → upsample`（PixelShuffle），参数 781,068，SRCNN 是三层 conv（约 5.7k 参数）；② 训练日志名由 `train.py` 的 `--model` 参数生成，留档日志为 `train_log_sr_generator_scale2_batch16_20261007.csv`；③ `build_model` 仅在 `--model srcnn` 时构建 SRCNN。修正覆盖 `README.md` / `README.zh-CN.md` / `results/README.md` / `REPORT.md` / `docs/API.md` / `deploy/streamlit/DEPLOY_STREAMLIT.md` / 交付材料与 CHANGELOG 1.2.0 历史条目（原文误记，加更正注）。**最重的一处不是改名**：README 的 ×2 复现命令原写 `--model srcnn`，照它跑不出 32.35（会训出一个真 SRCNN），已改 `--model generator`。代码级的 SRCNN 基线描述（`models.py`、架构清单、参考文献）不受影响、保留。
- **方法页评测表双重过时（`web/app/method/page.tsx`）**：×2 行仍显示 "SRCNN / TBD"（权重 1.2.0 已训出部署）；低光 ours 行仍是旧数字 18.18 / 0.739（部署为 18.32 / 0.746）；×2 的 bicubic 行是 Set5 参考值 33.66*，与本仓 DIV2K 口径不可比。现全表统一为本仓实测值：×2 bicubic 31.04 / 0.894、SRResNet 32.35 / 0.917、低光 U-Net 18.32 / 0.746，脚注同步改为口径说明。
- **评测口径表述自相矛盾（`results/README.md`）**：原文 "(full-image, one fixed crop)"——"full-image" 与 "one fixed crop" 互斥。厘清：表格数字由 `eval_baseline.py` 在**整张图**上测得（"full-image" 对这三个数字是准确的）；训练日志才是 96×96 中心块口径。并补实测差值：同一部署权重 × DIV2K val-100，中心块口径比全图**低 1.17 dB（×4）/ 1.42 dB（×2）**。

### Verified

- **三个报告数字在独立环境逐位复现**（Kaggle T4 + torch 2.11.0+cu128，本仓 HEAD `f76ca96`，官方 DIV2K valid-100 + LOL eval15，`eval_baseline.py` 未改一字）：×4 **27.47 / 0.7798**、×2 **32.35 / 0.9165**、低光 **18.32 / 0.7457**，与 `results/README.md` 两/四位小数一致；同 kernel 重跑逐位相同。顺带量化：低光逐图平均（1.3.0 口径）18.3205 vs 全局 MSE（旧路径）17.1645，旧口径低估 **1.156 dB**，与 1.3.0 条目在 8×256² 块上实测的 1.16 dB 方向、量级一致。

## [1.3.0] - 2026-11-01

指标改为**逐图计算再平均**，验证批大小与训练解耦，退化算子的抗锯齿行为显式写死。**报告口径已变，新旧训练日志的 `val_psnr` 不可直接比较**（见下）。

### Changed

- **指标聚合改为逐图（`train/metrics.py`）**：原实现用一个 batch 级全局 MSE 得到一个标量（`F.mse_loss(pred, target, reduction="mean")` 覆盖 B×C×H×W），`train.py` 再对这些 batch 标量求算术平均。这样报告值会随**验证批大小**变化——同一个模型、同一批图，仅改分组就差 1.16 dB（8 个 256² 块实测：逐图平均 26.172，batch=8 全局 MSE 25.009，拆成两组 4 张则 25.051）。现改为每张图各自算 PSNR/SSIM 再等权平均，聚合结果在结构上不再能"看见" batch。
- **验证批大小与训练解耦（`train/train.py`）**：新增 `--val_batch_size`（默认 1），不再复用 `--batch_size`。此前换个训练 batch 会顺带重排验证集，让指标变成训练超参的函数。
- **CSV 记录口径（`results/*.csv`）**：新增 `# val_aggregation=per_image_mean` 与 `# val_batch_size=<n>` 两行表头。不写清聚合方式的日志无法与另一份日志比较。
- **退化算子写死抗锯齿（`train/datasets.py`）**：`TF.resize(..., BICUBIC)` 显式补 `antialias=True`。该参数默认值在 torchvision 0.17 由 False 翻为 True，而本项目训练环境不锁 torchvision 版本，训练机与评测机可能不同版本。实测影响：同一权重同一张图，关掉抗锯齿后模型相对 bicubic 的增益从 **+0.57 dB 翻成 −1.19 dB**——胜负取决于这个开关，不能留给库默认值。

### Added

- `train/metrics.py`：`psnr_per_image` / `ssim_per_image`（返回 `(B,)`）、`aggregate()`（等权平均的唯一实现）、`psnr`/`ssim` 新增 `reduction="none"`、`evaluate_batch(..., per_image=True)`。
- `train/tests/test_protocol.py`：7 条测试锁定协议——逐图指标与 batch 划分无关（PSNR/SSIM 各一条）、聚合不等价于全局 MSE、`evaluate_batch` 自洽、等权平均、完美图不污染均值（inf 语义）、`datasets` 产出的 LR 必须等于显式 `antialias=True` 的结果且不等于 `False`。
- `train/tests/run_tests.py` 纳入 `test_protocol`（34 项全绿）。

### 影响范围（重要）

- **`scripts/eval_baseline.py` 的数字不变**：它本来就是逐图（batch=1）评测，旧口径在 batch=1 时与新口径等价。`results/README.md` 对比表里的 32.35 / 27.47 / 18.32 **不受本次改动影响**。
- **训练日志的 `val_psnr` 会系统性升高**：旧口径被 batch 内最难的那张图拉低。8 个 256² 块实测低估 1.16 dB；batch=16 且图像难度分散时更大。因此 `results/train_log_*_20261007.csv` 与今后新日志**不可直接相减**，跨协议比较一律以 `eval_baseline.py` 为准。
- **不影响已发布权重**：本次未改动任何模型结构或权重文件。

## [1.2.2] - 2026-10-08

补全上传守卫时序缺口、清理死依赖、固化 CI 覆盖率门禁、修正文档与过时测试。

### Fixed

- **Streamlit 上传守卫时序缺口（修订 1.2.1 的 OOM 修复）**：1.2.1 的守卫在 `Image.open(uploaded).convert("RGB")` **解码之后**才检查尺寸，超大图在解码阶段（如 8000×8000 ≈ 192MB RGB）已分配全图内存才被拦，仍可能压垮免费档 ~1GB 内存而 "Oh no." 反复重启。改为**先读 header `.size` 再决定**：超限图先等比缩小（LANCZOS）后解码；并新增 `Image.MAX_IMAGE_PIXELS = 50_000_000` 硬上限 + 显式 header 尺寸判断，超过 50 Mpx 在**解码前**直接拒绝（双语 `bomb_error` 提示 + `st.stop()`），绝不分配其位图。本机 playwright 实测：4000×3000 → 缩至 1265×949 正常出图；9000×9000 → 解码前拒绝、零崩溃。
- **`serve/model_loader.py` 注释与过时集成测试**：注释原称 "x2 has no trained weight / falls back to bicubic"，但 `serve/models/` 确有 `sr_generator_scale2.pt`、`get_sr_model(2)` 加载真模型——已更正为「SR 两档均发真权重，无 bicubic 回退」。随之修正 `tests/test_inference_integration.py` 中已**失败**的 `test_sr_scale2_falls_back_to_classical`（旧假设残留）→ `test_sr_scale2_uses_ml_engine_and_keeps_resolution`，并扩展 `_require_weight` 支持 `sr2`。CI 此前该测试红，现已绿。

### Changed

- **清除死依赖 gradio**：`requirements.txt` 移除 `gradio>=4.0`（仅服务于已删的 `serve/gradio_demo.py`）；`requirements.lock.txt` 手术式剪除 gradio 独占依赖闭包（gradio / gradio-client / hf-gradio，共享依赖如 fastapi/pydantic/httpx 保留），避免镜像徒增无用包。
- **CI 覆盖率门禁显式化**：pytest 命令加 `--cov-fail-under=75`，与 `pyproject.toml` 既有 `fail_under` 对齐，使门禁不依赖 pytest-cov 版本行为。
- **CI 纳入训练单元测试**：test job 新增 `python -m train.tests.run_tests` 显式步骤，训练逻辑回归在独立带标签的 gate 下暴露（离线缺失依赖时 skip 非 fail）。
- **`deploy/streamlit/requirements.txt` 加独立说明**：注明该文件为何独立于根 `requirements.txt`/`requirements.lock.txt`（Community Cloud 仅 CPU、pin CPU-only torch，避免把 CUDA/nvidia 19 个包拖进免费档）。

## [1.2.1] - 2026-10-08

README 展示页全面换新（低光 ×2 / SR×4 / SR×2 三档实测截图与案例图）；修复公开 Demo 反复崩溃（上传大图 OOM）。

### Added

- `assets/` 新增 7 张真实素材：低光 Demo 截图 ×2（暗色主题）、SR×4 Demo 截图 ×1（亮色主题，LR 111×170）、SR×2 Demo 截图 + ×2 案例三联图（原始上传 446×683 / 模型输入 LR 223×341 / ×2 输出 446×682）。`README.md` 与 `README.zh-CN.md` 的 "Running live" 展示段按任务分档重写，旧 `demo_live_lowlight.png` / `demo_live_sr.png` 移除。

### Fixed

- **公开 Demo 反复崩溃（根因：上传大图 OOM）**：`deploy/streamlit/streamlit_app.py` 此前对上传图片无像素上限，低光 U-Net 以全分辨率跑激活、SR×4 输出张量按 宽×高×12 字节膨胀，一张大图即可把 Community Cloud 免费档（约 1GB 内存）进程 OOM 杀掉，表现为 "Oh no." 空白页并反复重启。现新增 `MAX_INPUT_PIXELS = 1_200_000` 上传守卫：超限图自动等比缩小（LANCZOS）后再推理，并以双语 `st.caption` 明示缩放前后尺寸；只缩不放、绝不拒绝用户图。经本机 playwright 实测：1600×1200 上传 → 自动缩至 1265×949，SR×4 与低光均正常推理无崩溃。

### Changed

- （随 8092fff / f63b9f9 补记）Streamlit demo UI：侧栏训练注释逐行卡片化排列；新增模型输入 PNG 下载按钮；三面板说明改为逐面板图例式排版（中英）；修复 `st.info` 不支持 `unsafe_allow_html` 导致的说明区渲染失败（改用 markdown 硬换行）。

## [1.2.0] - 2026-10-07

三次训练对照完成，按槽位择优更新部署权重；首个 ×2 超分权重上线。

### Added

- `serve/models/sr_generator_scale2.pt`：首个自训 ×2 超分权重（SRResNet 生成器，AutoDL RTX 4090 batch16；1.2.0 条目原文误记为 SRCNN，2026-11-02 依权重结构与训练日志名更正）。全图验证 **32.35 / 0.917**，胜 bicubic 基线 31.04 +1.31 dB；此前 ×2 请求一直回退经典 bicubic（1.1.1 中"×2 无训练权重"的临时限制解除）。
- `deploy/streamlit/models/sr_generator_scale2.pt`：Streamlit demo 同步上线 ×2 真模型档位（加载逻辑按 `sr_*_scale{scale}.pt` 自动识别，零代码改动）。
- `results/train_log_*_batch16_20261007.csv` ×3 与 `results/logs_batch16_20261007/`：第 ②③ 次训练（batch16）完整日志留档，与第 ① 次（batch8）构成超参对照实验证据。
- `archive_private/docs/MODEL_SELECTION_TODO.md`（已移出主仓库至私有归档）：三次训练按槽位择优的决策记录（含评估口径说明、备份路径坑位与恢复验证）。

### Changed

- **低光部署权重更新**：`serve/models/lowlight.pt` 与 `deploy/streamlit/models/` 由第 ① 次权重（18.12 / 0.743）换为第 ③ 次权重（**18.32 / 0.746**，PSNR / SSIM 双指标同向胜出）。
- **SR ×4 部署权重保持第 ① 次产物**：27.47 / 0.780（第 ② 次新训 27.38 以 0.09 dB 险负）。三个部署槽位在全图口径下全部打赢各自基线：SR×4 27.47 / SR×2 32.35 / 低光 18.32。
- Streamlit demo 文案更新为三次训练择优结论（×2 / ×4 均标注自训模型与实测 PSNR）。
- 修正评估叙事：训练日志 val 数字跨协议不可比（历史随机裁剪 vs 现行确定性协议，见 1.1.1），槽位决策一律以 `scripts/eval_baseline.py` 全图同口径对比为准；batch16 日志名义上的大幅落后（23.34 / 17.20）主要为协议差异假象，同口径下新模型与旧代持平（×4）或更优（×2、低光）。

## [1.1.1] - 2026-10-07

修正依赖安装内容与训练/验证口径。模型结构与对外指标口径未改动；**已发布权重的重新训练在另行进行中**。

### Fixed

- 依赖锁定为 CPU 构建：根 `requirements.lock.txt` 此前解析出 CUDA 版 torch 并连带 38 个 `nvidia-*` / `cuda-*` / `triton` 包，与 CPU 部署环境不符。CI 安装与 `pip-audit` 审计的也是这一份。
- `deploy/hf_space/requirements.txt` 的 torch 约束补上上限，与另两端一致。
- 训练验证口径改为确定性：SR 验证集此前每轮随机裁剪，实测极差 7.35 dB，而 200 轮真实增益仅 +0.46 dB；低光验证集此前把 400x600 压成 128x128 正方形，后 100 轮指标标准差仅 0.0457，无法区分 checkpoint 优劣。两处均改为不引入随机性的口径。
- 验证 loader 传入固定 seed，消除 worker 随机性。
- 训练脚本支持断点续训（`--resume` / `--auto-resume` / `--save_every`），状态写入改为原子替换，避免中断产生截断文件导致续训崩溃。
- `scripts/download_data.sh --check` 改为核对文件数量（DIV2K 800/100、LOL 485/15），此前只判断目录非空：放 1 张图也会打印"数据就绪"并放行，训练照常开始。有意使用子集时用新增的 `--allow-partial` 显式放行。

### Changed

- 超分倍率默认值统一为 ×4（Web、FastAPI、Gradio、Streamlit、HF Space 五端）：×2 无训练权重，默认落在 bicubic 兜底上容易被误读为 AI 结果。
- 训练日志文件名带上 scale，避免 ×2 与 ×4 互相追加。既有日志同步改名。
- 移除正文中的自指性时间词（`DEPLOY_DIAGNOSIS.md`、`CHANGELOG.md`）。

### Removed

- `deploy/streamlit/requirements.lock.txt`：与实际安装内容不符，且 Streamlit 实际读取的是同目录的 `requirements.txt`。

## [1.1.0] - 2026-10-05

补齐工程完备性：测试与 CI 覆盖到前端，加上依赖漏洞扫描、接口限流，并补了 API 与运维文档。核心指标与训练权重未改动。

### Added

- `docs/API.md`：手写接口参考（端点、字段、错误码、环境变量），不再只依赖 FastAPI 自动生成的 `/docs`。
- `archive_private/docs/OPERATIONS.md`（已移出主仓库至私有归档）：部署形态、健康检查、日志、回滚方式与已知缺口清单。
- `scripts/download_data.sh`：建数据集目录结构 + 打印下载地址 + 校验就位情况（不自动下大文件）。
- 前端单元测试（`web/lib/api.test.ts`，vitest），覆盖 `predict()` 的端点选择与错误映射。
- CI 新增 `audit`（pip-audit 扫锁定依赖）与 `frontend`（tsc + vitest + next build）两个 job。
- 覆盖率门槛：`pytest-cov`，阈值 75%（配置在 `pyproject.toml`），当前实测 79.7%。
- `/api/predict` 的按 IP 令牌桶限流（进程内内存实现，内置默认值可用环境变量调整），超限返回 429。
- `Dockerfile` + `.dockerignore`：推理服务的容器镜像（Python 3.11-slim，非 root 运行，带 `HEALTHCHECK`，内置权重）。前端不在该镜像内。
- `README.md` 为英文主文档，中文版见 `README.zh-CN.md`。

### Changed

- README 功能特性按实际能力分述：4× 由自训 SRResNet 驱动，2× 走经典兜底（SRCNN ×2 未训练）。此前笼统写「支持 2×/4×」与实现不符。
- E2E 脚本 `tests/e2e/e2e.py` 改名 `test_e2e.py`，并加模块级 `pytest.skip`，确保它不会被 CI 当成浏览器用例拉起。
- 测试计数更新：28 → 29 passed（新增限流测试），另有 1 skipped（E2E）。

## [1.0.0] - 2026-10-04

首个正式发布版本：端到端图像复原流水线（超分辨率 + 低光增强）已闭环、可复现、已上线公开 Demo。

### Added

- 训练侧：SRCNN / SRResNet（含 PixelShuffle 与残差块）超分模型、低光 U-Net；DIV2K / LOL 数据加载；PSNR / SSIM 指标（高斯窗实现）；训练脚本（Adam + 余弦退火 + AMP + 可选 VGG 感知损失）与 TorchScript 导出。
- 推理侧：FastAPI 服务（`serve/app.py`），含经典方法兜底（Bicubic / 自适应伽马），无权重时开箱即用、有 `serve/models/*.pt` 时自动切换到 ML 引擎；`GET /api/health` 暴露当前引擎。
- 前端：Next.js 14 + Tailwind + TypeScript 上传与前后对比滑块。
- 部署：Streamlit Community Cloud 公开 Demo（`deploy/streamlit/`）已上线；HF Spaces 备选包。
- 测试：pytest 套件 28 项，20 个训练侧单元测试（含 8 项正确性测试：VGG 归一化、损失权重量级、SR 输出尺寸契约、数据管线配对一致性）+ 8 项 API 冒烟测试（全离线、无浏览器）。
- CI：GitHub Actions 工作流（`.github/workflows/ci.yml`），在 push / PR 时自动运行 pytest。
- 依赖锁定：`requirements.lock.txt` / `requirements-dev.lock.txt` / `deploy/streamlit/requirements.lock.txt`（pip-tools 生成，固定全部传递依赖）；前端 `web/pnpm-lock.yaml`。
- 自训权重：`serve/models/{sr_generator_scale4.pt, lowlight.pt}` 随仓库分发，`git clone` 即得可运行项目。
- 可复现证据：逐 epoch 训练日志（`results/train_log_*.csv`）、同口径评测脚本（`scripts/eval_baseline.py`）。
- 文档：中文 README、`PROGRESS.md`（进度与待办）、`DEPLOY.md`（部署与受限网络推送）。

### Changed

- 修复感知损失缺陷并重训：VGG 特征提取前补 ImageNet 归一化、像素/感知项权重显式化；SR ×4 由低于 bicubic 修复为 +0.77 dB（27.47 vs 26.69），低光相对不处理基线 +10.41 dB（18.18 vs 7.77）。
- 消除假放大：`predict_sr` 返回模型真实分辨率（`lr * scale`），移除二次 PIL 上采样。
- 低光修复：修正「越增强越暗」（训练域不匹配，改为加曝光门控）、padding 改用边缘反射消除接缝、补输出守卫。
- Streamlit 前端：复古像素风精修、双语（英/中）、暗/亮双主题，修复侧栏收起/展开与主题注入等部署期问题。
- 统一对外指标口径为全图验证值（与训练日志的随机裁剪口径区分说明）。

### Fixed

- 安全 / 入库审查：修复路径穿越、并发竞态、复现性、边界条件等 18 项缺陷；部署依赖契约由 `streamlit>=1.30` 上修为 `>=1.49`（`st.image(width="stretch")` 自 1.49 起支持）。
- 测试有效性：将形状测试升级为正确性测试，并用变异测试确认新套件能拦截真实缺陷；`test_loss_weights` 改读真实默认值。
- 推理服务新增 10 MB / 4 MP 输入限制（超限返回 413）。

### Security

- 全仓库扫描：无明文令牌、无敏感文件进入 Git 历史。
- 安全收尾：开发期使用的凭据已轮换，仓库不保留任何长期有效令牌。

### Removed

- 清理根目录噪音：`TOOLS_CHECKLIST.md`、`COMMIT_PLAN.md`（过时的内部过程文档）。

---

## 版本说明

- 1.0.0：项目主体（功能闭环 / 真实权重 / 可复现指标 / 公开 Demo）完成，作为开源的稳定基线。
- 尚未包含：SRCNN ×2 的权重训练（当前为 `TBD`，可用 `train/train.py --model srcnn --scale 2` 补训）。

[1.0.0]: https://github.com/ElijahZhao/pixelforge-image-restoration-/releases/tag/v1.0.0
