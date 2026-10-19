# MCCL 2.32.3 开源分支验证记录

- 分支：`opensource_musa_5.3.0_6.0.0_s5000`（GitLab `sw/mccl`）
- worktree：`/data/laihe/mccl-opensource-2.32.3`
- 基线：`origin/develop` @ `1101e358c44b7a9a9523e8cd5508ce7b47f88e30`（2026-12-09）
- 版本：MCCL 2.32.3（无后缀）、`RELEASE_MCCL` 2.6.0
- 主机：`worker32012`；`mthreads-gmi -L` 可见 8 张 MTT S5000（本轮只做编译验证）

## 1. 分支内容

分支在 `1101e358` 之上包含：发布规则与同步/审计/导出脚本、公开树生成、license
头补齐、内部引用清理、公开链接修复、EP 包归属信息回正、inspector 文档段删除、
验证记录。完整列表见 `git log --oneline origin/develop..HEAD`。

## 2. 审计结果

`release/opensource/audit-public-tree.sh` 运行结果：

```text
1/5 excluded paths absent from the tree          PASS
2/5 internal reference scan                      PASS
3/5 license header coverage                      PASS
4/5 archive export boundary                      PASS
5/5 archive completeness                         PASS
[audit] PASS
```

## 3. 编译验证

| 项 | 值 |
|---|---|
| `MUSA_HOME` | `/usr/local/musa-5.3.0` |
| 编译器 | clang 14.0.0，`mcc version 5.3.0` |
| 构建命令 | `make -j64 src.build MUSA_HOME=/usr/local/musa-5.3.0 BUILDDIR=<worktree>/build/musa-5.3.0` |
| 退出码 | 0 |
| error 行数 | 0 |
| warning 行数 | 22 |
| 日志行数 | 1374 |
| 日志 SHA256 | `060b6acb744f8eb1906628aef478cd538c806b6a082ecb9ca6b1f6202ba38010` |
| 动态库 | `build/musa-5.3.0/lib/libmccl.so.2.32.3`（177,821,896 B） |
| 静态库 | `build/musa-5.3.0/lib/libmccl_static.a`（194,058,562 B） |

库内版本字符串确认为 `2.32.3`（无后缀）。

### 3.1 单机运行验证

- `tools/mccl-test` 构建：退出码 0。
- 命令：`LD_LIBRARY_PATH=build/musa-5.3.0/lib:/usr/local/musa-5.3.0/lib ./build/all_reduce_perf -b 8 -e 64M -f 2 -g 2`
- 结果：退出码 0；`# Out of bounds values : 0 OK`；`# Avg bus bandwidth : 7.86241`（2 GPU，float sum）。
- 日志：`build/opensource-work/logs/smoke-allreduce-2gpu.log`，37 行，SHA256 `8fe0344c2fded4f83a67e8180c591a6b01984144ba98726c01c7b07ec0e1cee5`。

日志与构建目录在 worktree 的 `build/` 下，已被 `.gitignore` 忽略，不进入分支。

## 4. 导出审计

- 目录：`build/opensource-export/20261210-155037`
- 文件：781 个（公开树 + `tools/mccl-test` 子模块物化），另加 `SHA256SUMS`
- `SHA256SUMS` 自身 SHA256：`efc6790216879d369edb7820f1b4a07d3fb1d1c761b3f5507c58077b259224c0`
- 产物中不含 `release/`、`.gitmodules`、`unittest/`、`tests/`、`docs/`、`.ci/` 等内部路径

## 5. 允许例外与已接受事项

- **允许例外**：`https://www.rdmamojo.com/2014/06/30/working-unsignaled-completions/`
  （`src/transport/net_ib/p2p.cc`）目标页面已移除；NCCL master 同位置使用相同链接；
  你已特别允许保留。**在接受该特别允许的例外之后，所有链接可打开。**
- `https://docs.google.com/document/...`（`ext-profiler/example/README.md`）：用户
  确认可读；本机网络不可达。
- `https://www.gnu.org/software/make/manual/html_node/Empty-Recipes.html`
  （`src/device/Makefile`）：用户确认可打开；本机网络不可达。
- `setuptools>=77.0` 接受。
- 基线接受 `1101e358c44b7a9a9523e8cd5508ce7b47f88e30`。
- Git 历史中的旧内容允许保留（后续由用户 squash）。
- 第三方声明内容已由用户人工核对。
- 发布结构：MCCL 2.32.3、无 `pre`、`RELEASE_MCCL 2.6.0` 可对外；GitHub 分支/tag
  待议，不影响本次对外判断。
- 本轮编译与单机运行验证结果见第 3 节。

## 6. 同事复核命令

```bash
git fetch origin
git checkout opensource_musa_5.3.0_6.0.0_s5000
git worktree add /data/laihe/mccl-opensource-review opensource_musa_5.3.0_6.0.0_s5000
cd /data/laihe/mccl-opensource-review
release/opensource/audit-public-tree.sh
release/opensource/export-public-tree.sh
make -j64 src.build MUSA_HOME=/usr/local/musa-5.3.0 BUILDDIR=$PWD/build/musa-5.3.0
```

复核重点：公开树是否只含预期文件、审计是否 PASS、导出文件数/SHA256 是否与本节一致、
编译是否零 error。
