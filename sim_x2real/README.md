# sim_x2real：在官方 X2Real 仿真里跑 D1–D4（方案 A）

在 4090 主机（`ssh -p 6022 chase@www.shimmer.help`）上，用自变量官方仿真 X2Real 搭了本队 D1–D4 的场景，
由“模拟 WALLX”服务驱动量子1号完成任务并自动评分、录视频。

## 调用链

```
X2Real（Isaac Sim 6.0.1，量子1号 ex001 全身，G 夹爪）
  └─ 官方 Policy Space 网关 wallx_quanta_x1_whole_body（127.0.0.1:8001）
       └─ mock_wallx.py（127.0.0.1:8002，协议与 WALLX 原生服务一致）
```

- 动作格式：双臂末端相对开机位姿的 xyz + 欧拉角（外旋 xyz）偏移 + 夹爪（0 关、1 开），lift_link 坐标系，每块 32 帧（1/30 s 一帧）。
- 拿到 WALLX key 后，把 8002 换成“harness → 真 WALLX”即可，仿真侧不用改。

## 重要说明：模拟 WALLX 用了“作弊”信息

`mock_wallx.py` **不看图像**，靠 `hook/shida_state_hook.py` 在每次请求前导出的物体真实位姿（以及毛巾节点坐标）规划抓取。
所以这里的成功只证明：场景、协议、时序、IK 可达性、评分都是通的；**不代表 WALLX 零样本能做到同样的效果**。

## 最终结果（2026-11-23，严格评分：最后一个阶段检查全部物品的最终状态）

| Demo | 得分 | 仿真用时 | 视频 |
|---|---|---|---|
| D1 按色序拣选胶带装盒 | 10 / 10 | 99 s | [runs/x2real_D1_tapes_into_box.mp4](runs/x2real_D1_tapes_into_box.mp4) |
| D2 桌面垃圾分类 | 10 / 10 | 105 s | [runs/x2real_D2_trash_sorting.mp4](runs/x2real_D2_trash_sorting.mp4) |
| D3 按色序堆叠小方块 | 10 / 10 | 103 s | [runs/x2real_D3_stack_cubes.mp4](runs/x2real_D3_stack_cubes.mp4) |
| D4 掀开毛巾取物收纳 | 10 / 10 | 123 s | [runs/x2real_D4_towel_and_box.mp4](runs/x2real_D4_towel_and_box.mp4) |

- **评分方式：** 每个 Demo 5 个依次解锁的阶段，每阶段 2 分，满分 10 分。前 4 个阶段按顺序检查各物品是否到位；最后一个阶段检查**全部**物品仍在原位（D1 四卷都在盒内，D2 四件都在各自盘上且瓶子直立，D3 整座塔完好，D4 四件都在盒内且毛巾没盖回去），并要求双臂回零。
- 完整评分报告：`runs/*.report.jsonl`；最终画面：[runs/final_states.jpg](runs/final_states.jpg)。视频为左腕、头部、右腕三路相机拼接。
- 每个 Demo 只跑了一轮，场景不做随机化，所以**不能代表成功率**。调试中出现过随机性失败：D3 第四块方块松手时滑落，把塔底往机器人方向挪 1.5 cm 后成功。

## 目录

| 路径 | 作用 | 4090 上的位置 |
|---|---|---|
| `shida_x2real/make_assets.py` | 生成道具 USD（桌子、方块、盘子、胶带、盒子、瓶子、电池、纸巾、牌盒、提示卡、毛巾网格），尺寸颜色同 `sim/qx/scene.py` | `/home/chase/LZX/shida/assets_usd/` |
| `shida_x2real/gen_tasks.py` | 生成 D1–D4 场景 / 任务 / 评测套件 YAML | `x2real/manaenv/defination/shida/`、`shida_d*_suite.yaml` |
| `hook/shida_assets.py` | 注册上述道具为 X2Real 资产（毛巾为 FEM 表面可变形体） | `/home/chase/LZX/shida/hook/` |
| `hook/shida_terms.py` | 自定义评分项：毛巾不再盖住物品、毛巾在桌面上 | 同上 |
| `hook/shida_state_hook.py` | 每次策略请求前导出世界状态到 `shida/state/world.json`（仅调试用） | 同上 |
| `hook/run_shida.sh` | 启动某个 Demo：`run_shida.sh d3` | 同上 |
| `mock_wallx/mock_wallx.py` | 模拟 WALLX：按指令关键词选 D1–D4 脚本；闭环路点跟踪、抓取检查与重试、工作空间限位 | `/home/chase/LZX/shida/mock_wallx/` |
| `mock_wallx/restart_services.sh` | 同时重启 mock（8002）与官方网关（8001） | 同上 |
| `runs/` | 拉回本地的视频与截图 | — |

官方仓库文件一个都没改；新增内容只在 `manaenv/defination/shida*` 下，资产和钩子通过
`MANAENV_DEPENDENCY_SITE_PACKAGES=/home/chase/LZX/shida/hook` 加载。

## 运行

```bash
ssh -p 6022 chase@www.shimmer.help
cd /home/chase/LZX
shida/run_all.sh r7 d3 d1 d2 d4        # 依次跑，日志在 logs/，结果在 outputs/shida_d*/
```

单跑：`shida/mock_wallx/restart_services.sh && shida/hook/run_shida.sh d3`。
结果：`outputs/shida_d3/shida_quanta_d3_env/evaluation_report.jsonl`（分数）、`videos/combined/episode_*.mp4`（三路相机拼接）。

## 实测得到的量子1号参数（lift 0.379 m）

- 开机位姿：双臂夹爪基座在 lift_link 系 (0.349, ±0.266, 0.181)；指尖在基座前方 0.215 m。
- G 夹爪全开时两指尖相距约 21 cm；闭合时指尖向下画弧，扫到桌面高度。
- 头部俯仰：本模型正值朝下；看桌面用 +0.45 rad。
- 夹爪朝下时的可达范围（误差 < 6 mm）：抓取高度（TCP 0.80 m）x ≤ 0.56、y 越靠中线越短（y = 0 时 x ≤ 0.50）；
  TCP 0.86 m 时只到 x ≤ 0.44。超出后 IK 会“顶”桌子，曾把机器人推倒，因此 mock 把目标限制在 x 0.34–0.54、|y| ≤ 0.32、z ≤ 0.88。
- 底盘没有固定，大幅越界运动会翻车。

## 调试中踩到的坑（对真机任务设计和 harness 指令同样有参考价值）

1. **夹爪全开太宽（指尖相距约 21 cm）。** 全开去抓时，手指会扫倒旁边的瓶子，或卡在收纳盒壁上合不拢。
   小物件只开到 0.55（约 11 cm），只有 9 cm 宽的胶带卷才全开；放下物体时开到 0.45。
2. **回零姿态很低。** 夹爪水平朝前，离桌面只有约 16 cm，指尖伸到 x≈0.53。14 cm 高的瓶子放在这一带，回零时会被夹爪本体或指尖扫倒。
   所以回零时夹爪闭合；瓶子不放在手臂回零路线上；放完瓶子先沿 −x 方向把手指平移退出，再回零。
3. **高物体上方抬不过去。** TCP 最高约 0.88 m，比瓶顶（0.90 m）还低，拿着牌盒从瓶子旁边经过一定会撞上。
   所以先放矮的牌盒，再放瓶子。
4. **圆柱体侧躺会自己滚走。** 电池生成后滚下了桌，碰撞体改为八棱柱后不再滚动。
5. **CPU 物理下不能放布料。** Isaac Sim 6.0 已删除旧的粒子布料，X2Real 里的布料代码用不了。毛巾改用 FEM 表面可变形体，并单独配置 GPU 物理。
6. **固定不动的盒子会把机器人推走。** 盒子设为不可移动，手指松开时一旦碰到盒壁，反作用力会推动没有固定的底盘（D1 中机器人被推得转了约 95°）。
   D1 改为让手指沿盒子较宽的方向张开，每侧留约 4 cm 空隙。
7. **评分不能只看放下的那一刻。** 物品放好后仍可能被碰出去（D1 曾有一卷胶带弹出盒外），所以最后一个阶段要复查全部物品。
8. **夹爪关节读数判断不了是否抓住。** 抓住和抓空时都显示接近闭合，所以判断抓取成败要看物体有没有被抬起来。

## 已知限制

- D4 毛巾需要 GPU PhysX（`shida/physx_gpu.yaml`），速度约为 CPU 版的 1/3。
- 场景布局为了可达性比真机评测集更紧凑；真机桌面布局以主办方 A 榜为准。
