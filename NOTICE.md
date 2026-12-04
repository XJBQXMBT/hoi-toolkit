# 来源与第三方组件

## 内嵌组件

`hoi_toolkit/vendor/pathhomfast/` 内嵌了
[PathHomFast](https://github.com/WeilabMSU/PathHom)（Weilab, Michigan State University），
用于计算 GLMY 持久路径同调。

- 许可证：MIT（见 `hoi_toolkit/vendor/pathhomfast/LICENSE`）
- 我们只做封装调用，未修改其算法。

## 方法出处

- 高阶相互作用超网络：Feng et al., *PNAS* 2024, 121(40): e2412220121
- 相互作用树复形：Liu et al., arXiv:2412.02806
- GLMY 路径同调：Grigor'yan, Lin, Murran, Yau

## 未包含的内容

本仓库**不包含**任何第三方实验数据，也不包含论文作者的 R 脚本。
需要复现原文结果时，请从原始出处获取数据：

- PNAS 论文补充材料（Data S1 等）
- Hu et al., *Science* 2022, 378:85–89 的补充材料（六菌群落数据）
</EOF
cat > .gitignore <<'EOF'
__pycache__/
*.py[cod]
*.egg-info/
build/
dist/
.venv/
venv/
results/
.pytest_cache/
.DS_Store
Thumbs.db
*.rds
*.csv
!tests/fixtures/*.csv
