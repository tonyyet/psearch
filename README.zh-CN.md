# psearch

[English](README.md) | 简体中文

只搜索**你真正会去**的那些网站。`psearch` 读取浏览器历史，保留访问量最高的 100 个域名，
再把每次查询限定在这份名单里——检索走 Parallel.ai，重排由本地交叉编码器完成，最后按你
对每个站点的实际访问频次做个性化加权。

```
浏览器历史 (SQLite)  →  前 100 域名 (JSON 缓存)
        ↓
Parallel.ai /v1/search  (单次调用，或双桶 + RRF)
        ↓
本地交叉编码器重排 (flashrank / ONNX, CPU)
        ↓
log 缩放的访问先验 + 按域名衰减
        ↓
命令行 (rich)  或  网页界面 (FastAPI + 单个 HTML 文件)
```

## 安装

```bash
python -m venv .venv
source .venv/bin/activate      # Windows:  .venv\Scripts\activate
pip install -e .               # 或: pip install -e ".[dev]"

cp config.example.yaml config.yaml   # 调整排除域名、索引数量、重排模型
cp .env.example .env                 # 然后填入你的 Parallel key
```

`.env`：

```
PARALLEL_API_KEY=...
```

两个文件都被 git 忽略：`config.yaml` 描述的是**你本人**的浏览习惯，`.env` 存放凭据。
两者都不存在时，`psearch` 仍会用 `src/psearch/config.py` 里的内置默认值正常运行。

## 使用

```bash
psearch sync                  # 读取浏览器历史 → ~/.cache/psearch/top_domains.json
psearch query "rust 异步"      # 搜索，终端美化输出
psearch serve --open          # 打开本地界面 http://127.0.0.1:8000
```

`psearch sync` 会先把浏览器的 SQLite 文件复制到临时目录再读取，因此 Chrome 或 Firefox
开着的时候也可以安全执行。

常用参数：

```bash
psearch sync -b firefox -n 100          # 指定浏览器
psearch sync --db-path "…/Default/History"
psearch query "…" -k 5 --no-split --no-rerank --json
psearch serve --port 8100
```

## 排序是怎么做的

1. **检索。** 调用 `POST /v1/search`，把 `advanced_settings.source_policy.include_domains`
   设成缓存里的域名。请求载荷会先校验：不带协议、端口和路径，且
   `include_domains + exclude_domains` 不超过 Parallel 的 200 条上限。
2. **双桶拆分 + RRF**（默认开启）。A 桶是你访问最多的 25 个域名，B 桶是其余域名，各自
   `max_results: 20`。结果用倒数排名融合（reciprocal rank fusion，`k = 60`）合并，
   避免几个高频站点把名额全吃掉。
3. **本地重排。** 用 flashrank/ONNX 跑 `ms-marco-MultiBERT-L-12`，把
   `title | url_path | excerpt` 与查询一起打分，sigmoid 归一化到 `[0, 1]`。
   `--no-rerank` 或界面上的开关可以跳过这一步，方便和原始顺序对比。
4. **个性化。** `score = (1-α)·rerank + α·log(1+visits)/max(log(1+visits))`，`α = 0.08`；
   再做按域名的指数衰减 `γ^(n-1)`（`γ = 0.85`），并且前 *K* 条里每个域名最多占 3 席。

## 配置（`config.yaml`）

| 键 | 默认值 | 说明 |
| --- | --- | --- |
| `exclude_domains` | google、gmail、docs、slack… | 按域名族匹配：`google.com` 同时排除 `mail.google.com` 和 `google.com.hk` |
| `history.limit` | `100` | 索引保留多少个域名 |
| `retrieval.mode` | `fast` | `fast` \| `turbo` \| `basic` |
| `retrieval.split` | `true` | 双桶拆分 + RRF |
| `retrieval.bucket_a_size` | `25` | "访问最多"那一桶的大小 |
| `rerank.enabled` | `true` | 是否启用本地交叉编码器 |
| `rerank.model` | `ms-marco-MultiBERT-L-12` | 多语言（10.5 万词表）。`ms-marco-MiniLM-L-12-v2` 仅支持英文但快约 2.4 倍 |
| `rerank.max_length` | `192` | 每个（查询，段落）对的 token 上限 |
| `personalization.alpha` / `gamma` / `max_per_domain` / `top_k` | `.08` / `.85` / `3` / `10` | 后处理参数 |

## Web API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/` | 单页界面 |
| `GET` | `/api/search?q=&top=&mode=&split=&rerank=` | 返回 `results`、`latency_ms`、`scoring` |
| `GET` | `/api/domains` | 缓存域名、访问次数、上次同步时间、运行时状态 |
| `POST` | `/api/sync` | 重新读取浏览器历史（可选 `{"browser": "firefox"}`）；会先重载 `config.yaml`，所以手改的 `exclude_domains` 在这条路径上立即生效 |
| `POST` | `/api/domains/exclude` | `{"domain": "x.com"}` — 追加到 `config.yaml` 并从缓存中剔除 |

> 排除规则按**域名族**匹配，而不是精确匹配主机名：
>
> - 条目本身是注册域（`google.com`）时，会排除该主机、它的所有子域
>   （`mail.google.com`、`scholar.google.com`）**以及**地区变体
>   （`google.com.hk`、`google.co.jp`、`google.co.uk`）；
> - 条目本身是子域（`book.douban.com`）时，只排除这棵子树，父域 `douban.com`
>   仍留在索引里；
> - IP、`localhost` 以及单字母品牌（`t.co`）只匹配自身，所以 `t.co` 不会顺带
>   吃掉 `t.me`。
>
> 匹配依据是品牌标签，因此通用词可能过度匹配（`time.is` 会连带排除 `time.com`）；
> 真被影响到，把条目收窄成子域即可。排除项不占前 100 的名额，但列表很长通常说明
> 一条更宽的条目就够了。

交互式文档：`http://127.0.0.1:8000/api/docs`。

界面快捷键：`/` 聚焦搜索框，`j`/`k` 或 `↑`/`↓` 在结果间移动，`Enter` 打开当前结果，
`d` 展开前 100 域名抽屉，`Esc` 关闭。

## 测试

```bash
pytest              # 114 个测试，不需要联网
```

覆盖要点：被占用/WAL 模式的 SQLite 复制、域名归一化与域名族排除、200 条载荷上限、
RRF 排序、422/401/503 处理、衰减与每域上限的顺序、交叉编码器降级与分词器修复、
以及通过 `TestClient` 验证的 FastAPI 路由。

## 发布到 GitHub

仓库名 **`psearch`**，地址 `https://github.com/tonyyet/psearch`，使用
[GitHub CLI](https://cli.github.com/) 发布。

### 首次：创建远端并推送

```bash
gh auth status                 # 需要用带 `repo` scope 的账号登录
git init -b main               # 已有工作副本则跳过
git add -A
git commit -m "Initial commit"

gh repo create psearch --public --source=. --remote=origin --push
```

`--source=.` 表示用当前目录建仓，`--remote=origin` 顺手配好远端，`--push` 在同一
步推上 `main`。常用变体：

```bash
gh repo create psearch --private  --source=. --remote=origin --push   # 私有仓库
gh repo create psearch --public   --source=. --remote=origin --push \
  --description "Personal top-100 search engine" --add-topic search,privacy
```

远端已存在时，跳过 `gh repo create`，直接把 git 指过去：

```bash
git remote add origin https://github.com/tonyyet/psearch.git
git push -u origin main
```

### 日常推送

```bash
git add -A
git commit -m "…"
git push
```

### 哪些东西不能发出去

`gh repo create --source=.` 会把所有未被 `.gitignore` 忽略的文件都传上去，所以第一次
推送前先核对一遍：

| 路径 | 为什么留在本地 |
| --- | --- |
| `.env` | Parallel API key |
| `config.yaml` | 你的个人域名索引和排除列表——仓库里放的是 `config.example.yaml` |
| `~/.cache/psearch/` | 派生出来的前 100 缓存（默认本来就在仓库之外） |

用 `git status --short`（不应出现意外文件）或
`git ls-files | grep -E '\.env$|config\.yaml$'`（不应有任何输出）来确认。

### 发版本

```bash
gh release create v0.1.0 --generate-notes
```

> 以上操作都要求 `gh auth status` 里有 `repo` scope；如果之后要推 GitHub Actions
> 工作流，还需要 `workflow` scope，用 `gh auth login --scopes repo,workflow` 重新授权。

## 多语言

重排是整条链路里唯一对语言敏感的环节，也正是它让中文、日文、韩文查询过去几乎排得毫无
规律。

英文检查点（`ms-marco-MiniLM-L-12-v2`）带的是 30,522 词的**英文**词表。喂中文进去，大
多数字符变成 `[UNK]`；韩文音节被拆成谚文字母（`러` → `ᄅ ##ᅥ`）；所有候选都被打成
0.99 左右。分数挤在一起，最终顺序就由访问先验决定——结果看起来像你的书签列表。

在三个候选（相关 / 不相关 / 不相关）上实测，修改前后对比：

| 查询语言 | 修改前分差 | 修改后分差 |
| --- | --- | --- |
| 英文 | 0.983 | 0.991 |
| 中文 | **0.003** | 0.999 |
| 日文 | 0.999（顺序错误） | 0.999 |
| 韩文 | **0.011**（顺序错误） | 0.016（顺序正确） |

现在默认是 `ms-marco-MultiBERT-L-12`：mMARCO 训练，105,879 词表，覆盖拉丁、中日韩、
西里尔和阿拉伯字母。`max_length: 192` 下每次查询约 0.6 秒（拉丁文本）到 1.2 秒（中日韩），
约为旧英文模型的 2.4 倍，所以 `ms-marco-MiniLM-L-12-v2` 仍然保留可选。

要让中日韩真正可用，另外两处也得改：

- **词法兜底对中日韩是全盲的。** 它的分词正则是 `re.findall(r"[a-z0-9]+")`，对中文返回
  空列表，于是 ONNX 模型不可用时每个候选都是 0.0 分。现在会同时输出中日韩的单字**和**
  二元组（`取消` 承载语义，单字保证短查询也能命中）。
- **flashrank 自带的多语言包是坏的。** 它的 `ms-marco-MultiBERT-L-12.zip` 把 105,879 词
  的模型和 30,522 词的**英文**分词器配在一起，所以光改模型名毫无效果。`psearch` 会用
  `config.json` 里的词表大小做比对，发现不一致就用压缩包自带的 `vocab.txt` 重建
  `tokenizer.json`（原文件保留为 `tokenizer.json.orig`）。

四种语言里韩文最弱：mBERT 的词表把谚文拆成字母，因此顺序虽然正确，绝对分数偏低
（0.02 对 0.99）。如果韩文比延迟更重要，下一步是换基于 XLM-R 的重排模型
（`bge-reranker-v2-m3`）——它不在 flashrank 的模型库里，需要自己写 ONNX 加载器。

重排分数接近均匀（分差 < 0.02）时，现在会给出警告而不是悄悄降级——那正是词表或书写
系统不匹配的特征。

## 与原始设计的差异

与 [`implementation_plan.md`](implementation_plan.md) 有三处有意偏离，代码里都有注释：

- **重排检查点。** flashrank 并没有 `ms-marco-MiniLM-L6-v2`。设计文档里的名字，加上
  `ms-marco-MiniLM-L-6-v2` 和 `minilm-l6`，都被别名到英文的
  `ms-marco-MiniLM-L-12-v2`；实际默认是多语言的 `ms-marco-MultiBERT-L-12`，以保证非英文
  查询也能正确排序（见[多语言](#多语言)）。模型下载失败时会降级到能识别书写系统的
  BM25 式打分器，并在 `warnings` 里说明。
- **样式方案。** 界面是一个手写 HTML 文件加内联 CSS，没有用 CDN 引入 Tailwind，
  这样本地界面离线也能正常渲染。
- **流水线模块。** 抽出 `pipeline.py` 承载共享编排，命令行和 Web 应用不再各写一份。

另外值得知道：域名以**主机**为粒度（去掉 `www.`），所以 `old.reddit.com` 和
`reddit.com` 是两条独立条目。这让排除列表可以精确到子域，代价是同一个站点偶尔会占掉
100 个名额里的两个。

## 常见问题

| 现象 | 处理办法 |
| --- | --- |
| `No browser history database found` | 用 `--db-path` 指向你配置目录下的 `History` / `places.sqlite` |
| `PARALLEL_API_KEY is not set` | 在 `config.yaml` 同级创建 `.env` |
| Parallel 返回 `422` | 有域名以非法形式进了载荷——查一下 `/api/domains` |
| 首次查询很慢 | 重排模型正在下载 ONNX 权重（多语言模型约 99 MB）；Web 界面启动时会预加载 |
| 中日韩结果看起来随机，或 `warnings` 提到分数均匀 | 重排模型正在给它词表无法表示的书写系统打分——确认 `rerank.model` 是多语言默认值 |

## 许可

[MIT](LICENSE) © 2026 Tony Yet。

`psearch` 会把查询文本发给 Parallel.ai，但你的浏览历史和域名列表从不离开本机：历史只在
本地 SQLite 副本里读取，只有派生出的域名被用于限定 API 请求范围。
