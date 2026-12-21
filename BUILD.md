# 北京温榆河国际卡丁车赛道 v0.4.3 源码构建

## 环境

本地复现环境：Windows x64、CPython 3.12.10、NumPy 2.5.2、Pillow 12.3.0。
依赖版本固定在 `requirements.txt`。以下命令均从本目录执行，使用 PowerShell。

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

## 赛道配套文件

从 `Wenyu_Kart_0.4.3.zip` 解压 `content/tracks/wenyu_kart/` 下的非 KN5 文件到本目录同名路径。
保留 `data/`、`extension/`、`ui/` 的目录结构，以及 `models.ini` 和 `map.png`。
这 10 个文件的大小和 SHA-256 记录在 `PUBLIC_RELEASE.json`。
构建器生成模型和 `report.json`；配套配置、Lua、地图和预览沿用安装包。
已有的配套文件可以保留，运行完整哈希校验确认版本。

## 生成模型

```powershell
.venv/Scripts/python.exe -B src/ac/export.py --output content/tracks/wenyu_kart
```

生成 `content/tracks/wenyu_kart/wenyu_kart.kn5`，预期大小为 **441178128** 字节，SHA-256：

```text
8eb617dfd57fe044ec11b779ad32a4d3adcea03d4e45db77d3d7566d5c7862ff
```

`--output` 的默认值也是上述目录。导出器不安装到游戏目录，报告与 KN5 写入同一目标目录。
几何和纹理由源码、`type.json`、通用计时屏图 `standby.png` 生成。
导出过程不读取已发布的 KN5，不要求 Blender、游戏安装或原工作目录。

## 验证

```powershell
.venv/Scripts/python.exe -B src/ac/verify_release.py content/tracks/wenyu_kart
.venv/Scripts/python.exe -B src/ac/validate.py content/tracks/wenyu_kart/wenyu_kart.kn5 --strict
.venv/Scripts/python.exe -B src/ac/test_solid_colliders.py
.venv/Scripts/python.exe -B src/ac/test_wall_colliders.py
```

哈希校验覆盖安装包的 11 个赛道文件；未准备配套文件时可加 `--model-only` 校验 KN5。
严格验证器检查二进制结构、DDS、网格、计时标记、出生点和落地表面。
碰撞测试分别覆盖实体代理和轮胎墙。各命令退出码 0 表示通过。
`report.json` 是构建诊断文件，不属于正式安装包的哈希集合。
`PUBLIC_RELEASE.json` 的 ZIP 哈希标识对照包；本流程比较解包文件，不重建 ZIP。

## 仓库外测试

将除 KN5 外的赛道文件放到仓库外的临时目录，再指定它作为导出目标。例如目标为同级目录：

```powershell
.venv/Scripts/python.exe -B src/ac/export.py --output ../public-043-test/content/tracks/wenyu_kart
.venv/Scripts/python.exe -B src/ac/verify_release.py ../public-043-test/content/tracks/wenyu_kart
.venv/Scripts/python.exe -B src/ac/validate.py ../public-043-test/content/tracks/wenyu_kart/wenyu_kart.kn5 --strict
```

## 源码范围

`SOURCE_ALLOWLIST.txt` 逐项列出 `src/` 的发布白名单，包含构建依赖、模型数据、通用屏幕图和验证器。
发布范围为赛道构建所需文件；旧候选包、缓存、工作日志和部署脚本不进入白名单。
与原始生成模块相比，调整集中在输出参数、验证默认路径和独立测试的导入路径；模型与纹理计算保持不变。

## 本地复现结果

使用上述固定版本环境，在仓库外临时目录完成导出：

| 校验项 | 结果 |
| --- | --- |
| KN5 大小 | 441178128 字节 |
| KN5 SHA-256 | 与发布的模型完全一致 |
| 赛道文件哈希 | 11/11 匹配 |
| 严格格式与场景验证 | 0 错误、0 警告 |
| 实体代理、轮胎墙测试 | 均通过，退出码 0 |

`SOURCE_SHA256SUMS.txt` 记录白名单源码和数据的 SHA-256。
