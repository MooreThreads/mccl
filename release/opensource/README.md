# MCCL 开源发布线工具

本目录用于从内部 `develop` 生成 MCCL 公开树，只在开源发布分支上使用。
`release/` 目录已通过 `.gitattributes` 的 `export-ignore` 排除，不会出现在公开树中。

## 目录内容

| 文件 | 用途 |
|---|---|
| `public-paths.txt` | 从源分支取出的公开路径清单（按顶层路径） |
| `exclude-paths.txt` | 公开树中必须不存在的内部路径 |
| `gitattributes.template` | 生成到公开树根目录的 `.gitattributes` 导出边界 |
| `sync-public-tree.sh` | 从 `origin/develop` 重新生成公开树（不提交） |
| `audit-public-tree.sh` | 排除项、内部引用、license 头审计 |
| `export-public-tree.sh` | `git archive` + `tools/mccl-test` 子模块物化 + SHA256 |
| `DECISIONS.md` | 本版收录/排除决策与已知问题 |
| `SYNC-STATE.json` | 最近一次同步的源提交、规则版本和导出状态 |

## 使用

```bash
# 在开源发布 worktree 根目录执行
release/opensource/sync-public-tree.sh origin/develop
git status --short && git diff --stat
release/opensource/audit-public-tree.sh
release/opensource/export-public-tree.sh
```

## 发布前检查清单

- [ ] 当前分支是 `opensource_*`，且基于执行时最新的 `origin/develop`
- [ ] `git status` 只有预期改动
- [ ] `audit-public-tree.sh` 全部 PASS
- [ ] MUSA SDK 5.3.0 编译一次，零 error
- [ ] `export-public-tree.sh` 产物的文件数与 `SHA256SUMS` 已记录
- [ ] 同事按分支地址完成复核

## 约束

- 公开树只从 `develop` 生成，不在分支上人工搬运功能代码。
- 公开树专用修复（URL、license 头、元数据）应尽量回灌 `develop`；本分支内的修复记录在 `DECISIONS.md`。
- 公开树专用修复以 `public-fixes.patch` 保存，同步脚本会在取完内容后自动应用；修复回灌 `develop` 后应删除对应 patch 并重新生成，避免下一次同步丢失或重复应用。
- 不向 GitHub 推送，除非收到明确指令。
