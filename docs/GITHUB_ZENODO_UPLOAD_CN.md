# 将本复现包发布到 GitHub 和 Zenodo

## 1. 发布前检查

仓库地址已经写为
`https://github.com/chen930303/sharp-delay-margins-power-grids`。若希望公开
邮箱，请保留 `CITATION.cff` 中的 `email` 行；否则可在发布前删除。不要填写
尚未获得的 DOI。

先在本机验证：

```bash
python scripts/smoke_test.py
python scripts/run_all.py
```

确认 `data/processed/validation_summary.json`、CSV 和 `figures/` 已更新。

## 2. 新建 GitHub 公开仓库

在 GitHub 右上角选择 **New repository**，仓库名建议为
`sharp-delay-margins-power-grids`，选择 **Public**。由于本地包已有
README、许可证和 `.gitignore`，网页端不要再次初始化这些文件。

然后在本目录执行：

```bash
git init -b main
git add .
git status
git commit -m "Release reproducibility package v1.0.0"
git remote add origin https://github.com/chen930303/sharp-delay-margins-power-grids.git
git push -u origin main
```

GitHub 官方说明：

- 新建仓库：https://docs.github.com/en/repositories/creating-and-managing-repositories/creating-a-new-repository
- 推送已有本地仓库：https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github

GitHub 单文件硬限制为 100 MiB；本包的单个生成文件低于该限制。若以后
加入 EMT 波形使单文件接近 50 MiB，优先将原始大数据作为 Zenodo release
附件，或使用 Git LFS，而不是把巨型二进制文件直接提交到 Git。

## 3. 建立不可变版本

在仓库页面选择 **Releases → Draft a new release**，新建标签 `v1.0.0`，
标题写 `Reproducibility package v1.0.0`，说明中列出模型范围、主要 CSV、
固定随机种子、MATPOWER commit，以及“仅含单变流器组件级显式开关 EMT，
不含全网校准 EMT、CIL/HIL、实验室或现场数据”的边界。发布
Release 后不要改写该标签；有修订时发 `v1.0.1`。

官方说明：https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository

## 4. 用 Zenodo 生成 DOI

1. 登录 Zenodo，进入账户设置中的 GitHub 集成页并连接 GitHub。
2. 在列表中启用 `sharp-delay-margins-power-grids` 仓库。
3. 回到 GitHub 发布一个正式 Release（例如 `v1.0.0`）。
4. Zenodo 会归档该 Release 并生成“版本 DOI”和“概念 DOI”。论文应优先
   引用已用于审稿数据的版本 DOI；概念 DOI 可指向所有后续版本。
5. 在 Zenodo 核对作者、单位、许可证和描述。将 DOI 补入论文 Data
   availability、GitHub README 和 `CITATION.cff`，再发布 `v1.0.1`（若期刊
   要求首个归档版本本身包含 DOI，可先在 Zenodo 预留 DOI，再发布）。

官方说明：

- 启用仓库：https://help.zenodo.org/docs/github/enable-repository/
- 创建新版本：https://help.zenodo.org/docs/records/versioning/

## 5. 给 Energy 的推荐 Data availability 文本

> The source code, deterministic packet-delay traces, processed trajectories,
> and figure-generation scripts supporting this study are openly available at
> Zenodo, DOI: [insert version DOI], under the BSD 3-Clause License. The scripts
> retrieve the MATPOWER case39 and case118 topologies from a pinned official
> commit and record source checksums. The release includes a component-level
> explicit-switching EMT stress test, but no calibrated full-network EMT,
> controller/hardware-in-the-loop, laboratory, proprietary, or field data.

DOI 生成前可暂用 GitHub Release URL；投稿最终版应换成稳定 DOI。
