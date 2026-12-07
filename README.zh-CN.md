# psearch

[English](README.md) | 简体中文

只搜索**你真正会去**的网站：读取浏览器历史，留访问量最高的 100 个域名，把每次查询限定在这份名单里。检索走 Parallel.ai，本地交叉编码器重排，再按访问频次加权。

![psearch 界面](docs/img/ui.png)

## 安装

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e .
cp config.example.yaml config.yaml
cp .env.example .env      # 填 PARALLEL_API_KEY
```

两个文件都被 git 忽略，不建也能跑。

## 使用

```bash
psearch sync             # 读历史，生成域名缓存
psearch query "rust 异步"
psearch serve --open     # 本地界面 :8000
```

`sync` 先把历史库复制到临时目录再读，浏览器开着也安全。

## 排序

双桶检索 + RRF 融合 → 本地重排 → 访问先验与按域衰减。排除按域名族匹配，`google.com` 会连带 `mail.google.com` 和 `google.com.hk`。

## 文档

详细说明见 [docs/](docs/README.md)（英文）：架构、配置与排除规则、API、多语言、测试、常见问题。

## 测试

```bash
pytest     # 114 个测试，无需联网
```

## 许可

[MIT](LICENSE) © 2026 Tony Yet。查询文本会发给 Parallel.ai，浏览历史与域名不出本机。
