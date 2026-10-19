# MCCL 2.32.3 开源发布决策记录

- 基线：`origin/develop` @ `1101e358c44b7a9a9523e8cd5508ce7b47f88e30`（2026-12-09）
- 发布分支：GitLab `sw/mccl` 上的 opensource 发布分支
- 目标版本：MCCL 2.32.3，基于 MUSA SDK 5.3.0

## 1. 收录决策

- 收录 `origin/develop` 上的全部功能代码与示例，包括 2026-10-19 以后新增的
  `src/graph/auto_tuning.cc`、`src/gin/gin_capability.cc`、`src/misc/collconfig.cc`、
  `src/misc/encryption.cc`、`src/transport/net_ib/`、`src/plugin/rma*`、
  `src/include/musa_graph_compat.h`、`src/include/musa_context_compat.h` 等。
- 收录新增 `examples/06_device_api/10_*` 至 `14_*`、`examples/08_rma/03_large_window_register`：
  已在收录前扫描，未发现内部域名、内网 IP、绝对路径或内部链接。
- 版本信息：`MCCL 2.32.3`（无 `pre` 后缀）、`RELEASE_MCCL 2.6.0`；按你的决定，
  `RELEASE_MCCL 2.6.0` 可以对外出现。
- `tools/mccl-test` 保持为子模块（分支构建用）；公开导出时物化为普通目录，
  并排除 `.gitmodules`。

## 2. 排除决策

从公开树物理删除：`.ci/`、`.mthreads-ci.yml`、`.sast.yml`、`AGENT.md`、
`gen-cov.sh`、`run-unittest.sh`、`unittest/`、`tests/`、`docs/`、`bindings/ir/`。

保留在分支、但通过 `.gitattributes` 的 `export-ignore` 排除出公开树：
`release/`（本目录）、`.gitmodules`、`maint/`、`.github/`。

## 3. 本版合规修复

- 补齐新增源文件缺失的 license/copyright 头（见对应提交）。
- 清理 `bindings/mccl4py` 的内部主机、内网绝对路径和内部系统链接。
- 修复 `src/include/mttx3/mttx3.hpp` 中带空格的 GitHub 组织名和域名。
- 修正 `.gitattributes` 的 export-ignore 锚定方式：`tests/`、`docs/`、`unittest/`
  等目录模式改为根锚定，避免误排除 `contrib/mccl_ep/tests/`；审计脚本新增导出
  完整性检查（第 5 项）。
- 导出时修正 `tools/mccl-test/README.md` 中的仓库链接为
  `https://github.com/MooreThreads/mccl`（子模块内容不在本分支直接修改）。

## 3.1 公开树专用修复的保存

`release/opensource/public-fixes.patch` 保存公开树专用修复，`sync-public-tree.sh`
在取完 `develop` 内容后自动应用。修复回灌 `develop` 后应删除该 patch 并重新生成，
避免重复应用；回灌前不要跳过该 patch 直接同步。

## 4. 已接受事项与允许例外

- **允许例外**：`https://www.rdmamojo.com/2014/06/30/working-unsignaled-completions/`
  （`src/transport/net_ib/p2p.cc`）目标页面已移除，但 NCCL master 同位置也使用该
  链接；你已特别允许保留。除此链接外，公开树内的链接均可打开。
- **`setuptools>=77.0`**：接受，保持 `contrib/mccl_ep/python/pyproject.toml` 现值。
- **基线**：接受基于 `1101e358c44b7a9a9523e8cd5508ce7b47f88e30`；当前
  `origin/develop` 已前进，不再 rebase。
- **Git 历史**：允许保留历史中的旧内容；后续由你统一 squash。
- **第三方声明**：`ThirdPartyNotices.txt` 等内容已由你人工核对。
- **发布结构**：保留 `MCCL 2.32.3`、无 `pre` 后缀、`RELEASE_MCCL 2.6.0` 可对外；
  GitHub 分支和 tag 方案待议，该决策不影响本次对外判断。
- MCCL 文档站链接、fastsocket 克隆地址、topology 守护进程路径、DOCA peermem
  字符串均已在后续提交中修正。

## 5. 复核方式

1. `release/opensource/sync-public-tree.sh` 重新生成公开树，应与本分支一致。
2. `release/opensource/audit-public-tree.sh` 全部 PASS。
3. `release/opensource/export-public-tree.sh` 产出物文件数与 SHA256 记录在同事验证说明中。
4. MUSA SDK 5.3.0 编译一次，命令与结果见验证说明。
