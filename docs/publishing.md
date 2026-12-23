# 发布到 PyPI（Trusted Publishing）操作指南

仓库已配置好 GitHub Actions 发布流水线 `.github/workflows/publish.yml`：
推 GitHub Release（或手动 `workflow_dispatch`）时，自动构建 sdist + wheel，`twine check`
校验后，经 **PyPI Trusted Publishing（OIDC）** 发布 `hoi-toolkit`，**不需要保存任何 PyPI API token**。

> 当前状态（2026-12-23）：workflow 与本地构建验证已完成；`hoi-toolkit` 这个 PyPI 名称
> 仍空闲（`https://pypi.org/pypi/hoi-toolkit/json` 返回 404）。由于 PyPI 账号属于维护者，
> **首次发布只需你在 PyPI 网页做一次 “pending trusted publisher” 授权并创建 GitHub Release**，
> 之后每次发版全自动。

---

## 1. 首次发布：PyPI 端一次配置（约 2 分钟）

1. 登录 <https://pypi.org>（没有账号则先注册并开启 2FA——Trusted Publishing 要求 2FA）。
2. 打开 <https://pypi.org/manage/account/publishing/> → **Add a new pending publisher**。
3. 填写以下字段（必须与 workflow 精确匹配，大小写一致）：

   | 字段 | 值 |
   |---|---|
   | PyPI Project Name | `hoi-toolkit` |
   | Owner | `XJBQXMBT` |
   | Repository name | `hoi-toolkit` |
   | Workflow name | `publish.yml` |
   | Environment name | `pypi` |

4. 点击 **Add** 保存。这就是 “pending” publisher：项目尚不存在时，第一次成功发布会自动创建 `hoi-toolkit` 项目。

> 说明：workflow 的发布 job 指定了 `environment: pypi`，所以上面 Environment name 必须填
> `pypi`（不能留空）。GitHub 会在第一次运行发布 job 时自动创建 `pypi` 环境。

---

## 2. 触发发布

**方式 A（推荐）：创建 GitHub Release**

1. 进入仓库 <https://github.com/XJBQXMBT/hoi-toolkit/releases> → **Draft a new release**。
2. 选择已有标签 **`v0.7.0`**（指向 `7527dc4`，代码版本 `0.7.0`；workflow 会从默认分支读取、
   并 checkout 该标签的代码构建）。
3. 标题填 `v0.7.0`，说明可复制 `CHANGELOG.md` 中 `0.7.0` 一节。
4. 点击 **Publish release**。`.github/workflows/publish.yml` 的 `release: types: [published]`
   自动触发：
   - `build` job：`python -m build` 生成 `dist/hoi_toolkit-0.7.0.tar.gz` 与
     `dist/hoi_toolkit-0.7.0-py3-none-any.whl`，`twine check` 通过后上传 artifact；
   - `publish` job：下载 artifact，`pypa/gh-action-pypi-publish@release/v1` 用 OIDC 换取
     短期上传凭据，把两个文件发布到 PyPI。

**方式 B：手动触发**

GitHub 仓库 → **Actions** → **Publish to PyPI** → **Run workflow** → 选择 `main` → Run。
（适用于不创建 Release 的补发；注意同一版本号已存在时 PyPI 会拒绝，需先升级版本。）

---

## 3. 发布后验证

```bash
# 仓库页 / 包页
# https://pypi.org/project/hoi-toolkit/
# https://github.com/XJBQXMBT/hoi-toolkit/actions

# 干净环境安装（无需任何额外索引参数）
python -m pip install hoi-toolkit
python -c "import hoi_toolkit; print(hoi_toolkit.__version__)"   # 0.7.0
hoi-mcp --version
python -m hoi_toolkit primitive --demo 7.2 --max-degree 2
```

发布成功后，可在 README 把 `pip install hoi-toolkit` 作为首选安装方式（当前 README 已写入并
注明发布状态）。

---

## 4. 后续版本发布流程

1. 更新版本号（三处保持一致）：
   - `pyproject.toml` → `[project] version`
   - `hoi_toolkit/__init__.py` → `__version__`
   - `CITATION.cff` → `version`（及 `date-released`）
2. 在 `CHANGELOG.md` 顶部加新版本条目。
3. 提交并推送 `main`，确认 CI（`ci.yml`）绿色。
4. 打新标签并推送：`git tag -a v0.8.0 -m "..." && git push origin v0.8.0`。
5. 在 GitHub 创建对应 Release（Publish release），workflow 自动发布到 PyPI。
6. 如更换了 workflow 文件名或 environment 名，需同步更新 PyPI 的 Trusted Publisher 设置。

---

## 5. 本地预演（不发布）

发布前可在本地构建并检查产物，无需任何凭据：

```bash
python -m venv .venv-build
# Windows: .venv-build\Scripts\python  ·  Linux/macOS: .venv-build/bin/python
python -m pip install build twine
python -m build              # 生成 dist/hoi_toolkit-<version>.tar.gz 与 .whl
python -m twine check dist/*
```

本次 0.7.0 已实测：`hoi_toolkit-0.7.0-py3-none-any.whl`（约 153 KB）与 sdist（约 172 KB）
均通过 `twine check`；wheel 内含 `hoi_toolkit/mcp_server.py` 与 `hoi-mcp` 入口点；
在干净虚拟环境安装 wheel 后 `hoi-mcp` 握手与例 7.2 条形码输出正常。

---

## 6. 安全设计

- 不使用长期 `PYPI_API_TOKEN`；OIDC 短期凭据只在 `publish` job 中获取。
- `publish` job 只在仓库 `XJBQXMBT/hoi-toolkit` 运行，且受 GitHub Environment `pypi` 约束；
  可在仓库 **Settings → Environments → pypi** 添加 required reviewers 做人工发布审批。
- `build` job 只读代码并上传 artifact；`twine check` 在发布前拦住元数据/README 渲染问题。
- 第三方 action 固定主版本标签（`checkout@v7`、`setup-python@v7`、`upload-artifact@v7`、
  `download-artifact@v8`、`pypa/gh-action-pypi-publish@release/v1`）。

---

## 7. 常见问题

| 现象 | 原因与处理 |
|---|---|
| `invalid-publisher` / `Trusted publishing configuration not found` | PyPI 的 Owner / Repository / Workflow name / Environment name 与 workflow 不完全一致；逐字核对第 1 节表格（特别是 `publish.yml` 与 `pypi`） |
| `403` / environment 被拒 | GitHub 的 `pypi` 环境设置了保护规则（需审批）或只允许特定分支；在 Actions 页面批准部署，或检查 Settings → Environments |
| `File already exists` | PyPI 版本号不可复用；升级版本号后重新打 tag / 发 Release |
| 构建阶段 `twine check` 失败 | 检查 `README.md` 相对链接与 `pyproject.toml` 元数据；本地按第 5 节预演 |
| fork 中运行失败 | `publish` job 有仓库守卫 `if: github.repository == 'XJBQXMBT/hoi-toolkit'`，fork 不会发布 |
