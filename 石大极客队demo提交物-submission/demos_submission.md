# Demo 方案提交 / Demo Proposals

**具亮计划全球具身智能黑客松【深圳站】 / BRIGHT 2026 Embodied Agent Hackathon — Shenzhen**

队伍 / Team：石大极客队　联系邮箱 / Email：zhengh0517@qq.com

| 角色 / Role | 姓名 / Name | 电话 / Phone |
|---|---|---|
| 组长 / Leader | 郑好 | 19853228572 |
| 组员 / Member | 罗道斌 | 15264356086 |
| 组员 / Member | 李泽轩 | 13181333701 |

| 编号 | Demo | 难度 | 原子动作（去重） |
|---|---|---|---|
| D1 | 按色序拣选胶带装盒<br>Color-Sequence Tape Pick-and-Place | 简单 / Easy | 6 个：M1 M3 G1 M2 F1 P2 |
| D2 | 桌面垃圾分类<br>Tabletop Waste Sorting | 简单 / Easy | 6 个：M1 M3 G1 G2 F1 P2 |
| D3 | 按色序两两堆叠小方块<br>Color-Sequenced Two-Cube Stacking | 中等 / Intermediate | 6 个：M1 M3 G1 P2 F1 P3 |
| D4 | 掀开毛巾取物收纳<br>Uncovering and Storing Items under a Towel | 中等 / Intermediate | 9 个：M1 M3 F1 D1 C1 P2 G1 G2 M2 |
| D5 | 按色序对折毛巾一次并入盒<br>Color-Sequenced Single-Fold Towel Storage | 困难 / Challenging | 7 个：M1 M3 F1 D3 C1 M2 P2 |

**仿真说明 / Simulation**

本提交物中的执行视频来自我队自主搭建的仿真环境。我队根据自行设计的任务场景，以及官方提供的量子1号 Pro 真机参数（官方 SDK 中的机器人 URDF 模型、关节限位与夹爪行程），在 MuJoCo 中分别构建了各任务场景，道具按实物尺寸与照片建模，并基于该仿真进行任务调试。视频均为机器人头部相机第一视角；每个视频附有对应的运行记录（JSON），包含成功判定与逐步事件记录。

The execution videos in this submission come from a simulation environment built by our team. Based on the task scenarios we designed and the official Quanta X1 Pro robot parameters (the robot URDF model, joint limits and gripper stroke from the official SDK), we built each task scene in MuJoCo, modelled the props from their measured sizes and photos, and used the simulation to debug the tasks. All videos are from the robot's head camera (first-person view); each video comes with a run log (JSON) containing the success check and a step-by-step event record.

---

## D1（简单 / Easy）：按色序拣选胶带装盒
## Color-Sequence Tape Pick-and-Place

### 1. 任务描述 / Task description

桌面上散放红、黑、土黄、紫四个纯色小胶带，旁边放置一个棕色收纳盒和一张颜色顺序提示纸，纸上自上而下排列若干颜色条。机器人识别提示纸上颜色条自上而下的顺序，以此确定胶带的拾取顺序，并按该顺序依次将对应颜色的胶带从桌面拿起，放入收纳盒中。

Four solid-color tape rolls (red, black, dirty yellow, purple) are scattered on the table, next to a brown storage box and a color-sequence card showing color bars from top to bottom. The robot reads the top-to-bottom order of the color bars to determine the picking order, then picks up the tape of each color in that order and places it into the storage box.

### 2. 道具列表 / Required objects and props

| 序号 | 名称 / Name | 数量 | 尺寸 / Size | 材质 / Material | 颜色 / Color | 照片 / Photo |
|---|---|---|---|---|---|---|
| 1 | 纯色小胶带（红色）<br>Solid-color tape roll (red) | 1 | 外径 9 cm，内径 2.6 cm，宽 2 cm | 缎面丝带卷，纸质卷芯 | 红色 | `photos/tape_red.jpg` |
| 2 | 纯色小胶带（黑色）<br>Solid-color tape roll (black) | 1 | 外径 9 cm，内径 2.6 cm，宽 2 cm | 缎面丝带卷，纸质卷芯 | 黑色 | `photos/tape_black.jpg` |
| 3 | 纯色小胶带（土黄色）<br>Solid-color tape roll (dirty yellow) | 1 | 外径 9 cm，内径 2.6 cm，宽 2 cm | 缎面丝带卷，纸质卷芯 | 土黄色 | `photos/tape_dirty_yellow.jpg` |
| 4 | 纯色小胶带（紫色）<br>Solid-color tape roll (purple) | 1 | 外径 9 cm，内径 2.6 cm，宽 2.5 cm | 缎面丝带卷，纸质卷芯 | 紫色 | `photos/tape_purple.jpg` |
| 5 | 棕色收纳盒<br>Brown storage box | 1 | 长 25 cm，宽 18 cm，高 7.5 cm（敞口） | 瓦楞纸板 | 棕色 | `photos/box_brown.jpg` |
| 6 | 颜色顺序提示纸（胶带）<br>Color-sequence card (tapes) | 1 | — | 纸质（打印） | 自上而下：红、黑、土黄、紫 | `photos/胶带颜色顺序.png` |

### 3. 任务执行步骤 / Task execution steps

1. 机械臂移动至观察位，识别提示纸上颜色条自上而下的顺序，以及各胶带与收纳盒的位置。
   Move to the observation pose; read the top-to-bottom order of the color bars and locate the tapes and the box.
2. 按顺序确定当前目标颜色，由距离较近的一侧机械臂对准该颜色的胶带。
   Take the next color in the order; the nearer arm aligns with the tape of that color.
3. 夹爪下降并夹持胶带。
   Lower the gripper and grasp the tape.
4. 抬起胶带，越过盒壁移动至收纳盒上方。
   Lift the tape over the box wall to above the box.
5. 下降至盒内，检测到触底后松开夹爪，将胶带放入盒中。
   Lower it into the box; on detecting contact with the bottom, open the gripper to place it.
6. 重复步骤 2–5，直至提示纸上的颜色全部完成，机械臂复位。
   Repeat steps 2–5 until every color on the card is done, then return to the home position.

**原子动作拆解 / Atomic-action breakdown**

| 步 | 原子动作 | 执行臂 | 动作说明 | 物理介质 | 精度要求 | 精度修正 |
|---|---|---|---|---|---|---|
| 1 | **M1** Move_Free | 双臂 / both | 移动至桌面上方观察位，识别提示纸色条顺序及各胶带、收纳盒位置 | 开阔空间 | 末端到位误差 < 1 cm | 到位后静止再取图 |
| 2 | **M3** Align_Coarse | 近侧臂 / nearer arm | 夹爪移动至当前目标颜色胶带正上方 | 开阔空间 | 中心偏差 ≤ 2 cm | 手眼相机二次定位修正 |
| 3 | **G1** Grasp_Rigid_Easy | 同上 / same | 从上方夹持平放胶带的外圈 | 圆环形刚体（平放的胶带卷） | 夹持位置过胶带圆心，偏差 ≤ 1 cm | 夹爪电流达到阈值确认夹持；未夹住则重新定位后再抓 |
| 4 | **M2** Move_Obstacle | 同上 / same | 抬起胶带，越过收纳盒盒壁移动至盒内上方 | 障碍物附近空间（盒壁） | 胶带底部高于盒壁 ≥ 3 cm | 依据深度图测得的盒壁高度规划轨迹 |
| 5 | **F1** Touch_Detect | 同上 / same | 在盒内缓慢下降，检测到胶带触底即停止 | 胶带与盒底接触 | 触底后继续下压 < 5 mm | 电流阈值触发停止 |
| 6 | **P2** Place_Coarse | 同上 / same | 张开夹爪，将胶带留在盒内后抬臂退出 | 刚体置于盒底 | 胶带整体位于盒内（容差 > 2 cm） | 相机复检，未入盒则重新执行步骤 2–6 |

循环：步骤 2–6 按提示纸颜色顺序对每个胶带重复执行

**泛化能力 / Generalization**

- 位置泛化：胶带在作业区内随机摆放；收纳盒与提示纸位置可调整
- 人为干扰：执行中人为挪动下一个目标胶带；将已放入的胶带取出放回桌面；短暂遮挡相机
- 视觉与背景：更换桌面背景颜色与光照

**作业空间与安全 / Workspace and safety**：全部操作在标准操作台作业空间内完成；道具为轻质胶带与纸质卡片，无尖锐边缘，无液体

### 4. 任务执行视频 / Execution video

仿真执行视频（头部相机第一视角） / Simulation execution video (head camera, first-person view)

- 视频 / Video：`videos/D1_tape_sequence.mp4`
- 运行记录 / Run log：`videos/D1_tape_sequence.json`

仿真中机器人读取提示纸色条顺序（红、黑、土黄、紫），并按该顺序将 4 个胶带依次放入收纳盒，成功判定通过。

In simulation, the robot reads the bar order on the card (red, black, dirty yellow, purple) and places the four tape rolls into the storage box in that order; the success check passes.

---

## D2（简单 / Easy）：桌面垃圾分类
## Tabletop Waste Sorting

### 1. 任务描述 / Task description

桌面上放置三个不同颜色的盘子：蓝色代表可回收垃圾，红色代表有害垃圾，黄色代表其他垃圾。桌面上另摆放多种物品，包括一粒电池（有害垃圾）、一个饮料瓶（可回收垃圾）、一个纸牌盒（可回收垃圾）和一包小包餐巾纸（其他垃圾）。机器人识别桌面上各物品所属的垃圾类别，逐一将其抓取并放入相应颜色的盘子中。

Three plates of different colors are on the table: blue for recyclable waste, red for hazardous waste and yellow for other waste. Several items are also on the table: a battery (hazardous), a beverage bottle (recyclable), a playing-card box (recyclable) and a pocket tissue pack (other waste). The robot identifies the waste category of each item, then picks the items up one by one and places each onto the plate of the matching color.

### 2. 道具列表 / Required objects and props

| 序号 | 名称 / Name | 数量 | 尺寸 / Size | 材质 / Material | 颜色 / Color | 照片 / Photo |
|---|---|---|---|---|---|---|
| 1 | 电池<br>Battery | 1 | 1 号电池，近圆柱体，直径 3.23 cm，高 5.9 cm | 金属外壳 | 黑色机身，金色顶部 | `photos/battery.jpg` |
| 2 | 饮料瓶（空瓶）<br>Beverage bottle (empty) | 1 | 容量 220 g，直径 5 cm，高 14.5 cm | 塑料 | 白色（瓶身带绿色印刷图案） | `photos/bottle.jpg` |
| 3 | 纸牌盒<br>Playing-card box | 1 | 长 9 cm，宽 5.8 cm，厚 1.8 cm | 纸质 | 白色为主，带蓝、红色印刷图案 | `photos/card_box.jpg` |
| 4 | 小包餐巾纸（未拆封）<br>Pocket tissue pack (sealed) | 1 | 长 7.3 cm，宽 5.4 cm，厚 2 cm | 纸巾，塑料包装 | 蓝色 | `photos/tissue.jpg` |
| 5 | 盘子（蓝色）<br>Plate (blue) | 1 | 口径 18 cm，高 1.2 cm | 纸质（纸盘） | 蓝色 | `photos/plate_blue.jpg` |
| 6 | 盘子（红色）<br>Plate (red) | 1 | 口径 18 cm，高 1.2 cm | 纸质（纸盘） | 红色 | `photos/plate_red.jpg` |
| 7 | 盘子（黄色）<br>Plate (yellow) | 1 | 口径 18 cm，高 1.2 cm | 纸质（纸盘） | 黄色 | `photos/plate_yellow.jpg` |

### 3. 任务执行步骤 / Task execution steps

1. 机械臂移动至观察位，识别各物品的类别与位置，以及三个盘子的颜色与位置。
   Move to the observation pose; identify the category and position of each item and the color and position of the three plates.
2. 选定下一件物品，由距离较近的一侧机械臂对准该物品。
   Select the next item; the nearer arm aligns with it.
3. 夹爪下降并抓取物品。
   Lower the gripper and grasp the item.
4. 抬起物品，移动至对应颜色盘子的上方。
   Lift the item and move it above the plate of the matching color.
5. 下降至盘面，检测到接触后松开夹爪，将物品放入盘中。
   Lower it onto the plate; on detecting contact, open the gripper to place it.
6. 重复步骤 2–5，直至桌面物品全部分类完毕，机械臂复位。
   Repeat steps 2–5 until all items are sorted, then return to the home position.

**原子动作拆解 / Atomic-action breakdown**

| 步 | 原子动作 | 执行臂 | 动作说明 | 物理介质 | 精度要求 | 精度修正 |
|---|---|---|---|---|---|---|
| 1 | **M1** Move_Free | 双臂 / both | 移动至观察位，识别各物品类别、位置及三个盘子的颜色与位置 | 开阔空间 | 末端到位误差 < 1 cm | 到位后静止再取图 |
| 2 | **M3** Align_Coarse | 近侧臂 / nearer arm | 夹爪对准当前待分类物品 | 开阔空间 | 中心偏差 ≤ 2 cm | 手眼相机二次定位修正 |
| 3 | **G1** Grasp_Rigid_Easy | 同上 / same | 抓取饮料瓶（圆柱体）、纸牌盒与小包餐巾纸（长方体） | 规则形状物体（塑料瓶、纸盒、软包装） | 夹持物体中段 | 空瓶与软包装易变形，夹持电流设上限 |
| 4 | **G2** Grasp_Rigid_Hard | 同上 / same | 抓取电池（表面光滑、反光的金属圆柱体） | 易滑金属圆柱体 | 沿电池长轴中部夹持，偏差 ≤ 5 mm | 夹爪电流确认夹持；滑落则重新定位后再抓 |
| 5 | **F1** Touch_Detect | 同上 / same | 移至对应颜色盘子上方后下降，检测到物品触及盘面即停止 | 物品与盘面接触 | 触盘后继续下压 < 5 mm | 电流阈值触发停止 |
| 6 | **P2** Place_Coarse | 同上 / same | 张开夹爪，将物品留在盘中后抬臂退出 | 物品置于盘内 | 物品整体位于正确颜色的盘子内（容差 > 2 cm） | 相机复检，放错或落在盘外则重新处理 |

循环：步骤 2–6 对每件物品重复执行；饮料瓶、纸牌盒、餐巾纸用步骤 3，电池用步骤 4

**泛化能力 / Generalization**

- 位置泛化：物品在作业区内随机摆放；三个盘子的位置与左右顺序可调整
- 人为干扰：执行中人为挪动待抓物品；将已放入盘中的物品取回桌面；挪动盘子
- 视觉与背景：更换不同外观的饮料瓶、纸牌盒与餐巾纸；更换桌面背景颜色与光照

**作业空间与安全 / Workspace and safety**：全部操作在标准操作台作业空间内完成；饮料瓶为空瓶、无液体；电池完好无破损

### 4. 任务执行视频 / Execution video

仿真执行视频（头部相机第一视角） / Simulation execution video (head camera, first-person view)

- 视频 / Video：`videos/D2_waste_sorting.mp4`
- 运行记录 / Run log：`videos/D2_waste_sorting.json`

仿真中机器人识别 4 件物品的垃圾类别，并将其分别放入对应颜色的盘子（饮料瓶放置后保持直立），成功判定通过。

In simulation, the robot identifies the waste category of the four items and places each on the plate of the matching colour (the bottle stays upright); the success check passes.

---

## D3（中等 / Intermediate）：按色序两两堆叠小方块
## Color-Sequenced Two-Cube Stacking

### 1. 任务描述 / Task description

桌面上放置一个粉色盘子、红黄绿蓝四个小方块和一张颜色顺序提示纸。机器人从上到下读取色条，按顺序将方块两两成组，在粉盘内从机器人视角由左到右摆放。每组先放底块，再将第二块叠在底块上。当前堆达到两个方块后，在下一位置另起一堆。末组若只剩一个方块，将其放在下一堆位置。以红、黄、绿、蓝为例，第一堆红底黄顶，第二堆绿底蓝顶。

The table holds a pink plate, four colored cubes (red, yellow, green and blue), and a color-sequence card. Read the bars from top to bottom and group consecutive cubes in pairs. Build the stacks on the pink plate from left to right as seen by the robot. Place the first cube of each pair as the base and stack the second cube on top. After a stack reaches two cubes, start a new stack at the next position. Place any single remaining cube at the next stack position. For red, yellow, green and blue, the first stack is red under yellow and the second is green under blue.

### 2. 道具列表 / Required objects and props

| 序号 | 名称 / Name | 数量 | 尺寸 / Size | 材质 / Material | 颜色 / Color | 照片 / Photo |
|---|---|---|---|---|---|---|
| 1 | 小方块（红色）<br>Small cube (Red) | 1 | 2.5 × 2.5 × 2.5 cm | 泡沫（EVA） | 红色 | `photos/cube_red.png` |
| 2 | 小方块（黄色）<br>Small cube (Yellow) | 1 | 2.5 × 2.5 × 2.5 cm | 泡沫（EVA） | 黄色 | `photos/cube_yellow.png` |
| 3 | 小方块（绿色）<br>Small cube (Green) | 1 | 2.5 × 2.5 × 2.5 cm | 泡沫（EVA） | 绿色 | `photos/cube_green.png` |
| 4 | 小方块（蓝色）<br>Small cube (Blue) | 1 | 2.5 × 2.5 × 2.5 cm | 泡沫（EVA） | 蓝色 | `photos/cube_blue.png` |
| 5 | 盘子（粉色）<br>Plate (pink) | 1 | 口径 18 cm，高 1.2 cm | 纸质（纸盘） | 粉色 | `photos/plate_pink.jpg` |
| 6 | 颜色顺序提示纸（小方块）<br>Color-sequence card (cubes) | 1 | — | 纸质（打印） | 自上而下：红、黄、绿、蓝 | `photos/小方块颜色顺序.png` |

### 3. 任务执行步骤 / Task execution steps

1. 机械臂移动至观察位，识别提示纸上颜色条自上而下的顺序，以及各小方块与粉色盘子的位置。
   Move to the observation pose; read the top-to-bottom order of the color bars and locate the cubes and the pink plate.
2. 按顺序确定当前目标颜色，由距离较近的一侧机械臂对准并抓取该颜色的小方块。
   Take the next color in the order; the nearer arm aligns with and grasps the cube of that color.
3. 本组第一块放在粉盘内下一位置作为底块。
   Place the first cube of each pair at the next position in the pink plate.
4. 本组第二块对准底块中心，缓慢下降，接触后松爪并抬臂。
   Align the second cube over its base, lower slowly, release on contact and withdraw.
5. 每堆达到两块后另起一堆。完成色序后，检查盘内各堆的左右顺序、上下颜色，以及松手后是否保持稳定 3 秒。
   Start a new stack after two cubes. Check the left-to-right order, the bottom and top colors, and stability for three seconds after release.

**原子动作拆解 / Atomic-action breakdown**

| 步 | 原子动作 | 执行臂 | 动作说明 | 物理介质 | 精度要求 | 精度修正 |
|---|---|---|---|---|---|---|
| 1 | **M1** Move_Free | 双臂 / both | 移动至观察位，识别提示纸色条顺序及各小方块、粉色盘子位置 | 开阔空间 | 末端到位误差 < 1 cm | 到位后静止再取图 |
| 2 | **M3** Align_Coarse | 近侧臂 / nearer arm | 夹爪移动至当前目标颜色小方块正上方 | 开阔空间 | 中心偏差 ≤ 2 cm | 手眼相机二次定位修正 |
| 3 | **G1** Grasp_Rigid_Easy | 同上 / same | 夹爪与方块侧面平行，从上方夹持小方块 | 轻质正方体（泡沫） | 夹持位置过方块中心，偏差 ≤ 5 mm | 夹爪电流达到阈值确认夹持；未夹住则重新定位后再抓 |
| 4 | **P2** Place_Coarse | 同上 / same | 新一组的首块放在粉盘内下一落点，另起一堆 | 方块置于盘子内 | 方块整体位于盘内，各堆从机器人视角由左到右排列 | 相机复检新底块位置 |
| 5 | **M3** Align_Coarse | 近侧臂 / nearer arm | 本组第二块移到该组底块正上方，使两者中心对齐 | 开阔空间（方块堆上方） | 与下层方块中心偏差 ≤ 5 mm，棱边方向偏差 ≤ 10° | 以相机检测的底块中心与朝向为目标修正 |
| 6 | **F1** Touch_Detect | 同上 / same | 缓慢下降，检测到方块接触下层方块即停止 | 方块与下层方块接触 | 接触后继续下压 < 3 mm | 电流阈值触发停止 |
| 7 | **P3** Place_Stack | 同上 / same | 松爪，将第二块叠在本组底块上，抬臂退出 | 刚体垂直堆叠 | 每堆最多两块，松手后稳定 3 秒 | 相机复检颜色顺序与稳定性，偏移过大时重新堆叠 |

循环：每组底块执行原子动作 2–4；每组顶块执行 2、3、5–7

**泛化能力 / Generalization**

- 位置泛化：小方块在作业区内随机摆放，朝向随机；盘子与提示纸位置可调整
- 人为干扰：第一堆完成且夹爪离开后，裁判可取下其顶块。机器人恢复第一堆，再按色序继续摆放。
- 视觉与背景：更换桌面背景颜色与光照

**作业空间与安全 / Workspace and safety**：全部操作在标准操作台作业空间内完成；方块为轻质泡沫块，每堆最高约 5 cm。

### 4. 任务执行视频 / Execution video

MuJoCo 脚本场景演示（头部相机第一视角） / Scripted MuJoCo scene demonstration (head camera)

- 视频 / Video：`videos/D3_cube_stacking.mp4`
- 运行记录 / Run log：`videos/D3_cube_stacking.json`

MuJoCo 脚本场景演示中，机器人按红、黄、绿、蓝的色序在粉盘内完成两堆。左堆红底黄顶，右堆绿底蓝顶，松手后均保持稳定 3 秒。

In the scripted MuJoCo demonstration, the robot reads red, yellow, green and blue and builds two stacks on the pink plate. Red supports yellow on the left and green supports blue on the right. Both stay stable for three seconds after release.

---

## D4（中等 / Intermediate）：掀开毛巾取物收纳
## Uncovering and Storing Items under a Towel

### 1. 任务描述 / Task description

桌面上放置一粒电池、一包小包纸巾、一个纸牌盒和一个胶带四件物品，物品上方平铺盖着一条毛巾，旁边放置一个棕色收纳盒。机器人双臂夹住毛巾的两个角，将毛巾掀开并放到桌面一侧，然后识别露出的物品，逐一将其抓取并放入收纳盒中。

A battery, a pocket tissue pack, a playing-card box and a tape roll are on the table, covered by a towel laid flat over them, next to a brown storage box. The robot grips two corners of the towel with both arms, lifts it off and places it to one side of the table, then identifies the uncovered items and picks them up one by one into the storage box.

### 2. 道具列表 / Required objects and props

| 序号 | 名称 / Name | 数量 | 尺寸 / Size | 材质 / Material | 颜色 / Color | 照片 / Photo |
|---|---|---|---|---|---|---|
| 1 | 电池<br>Battery | 1 | 1 号电池，近圆柱体，直径 3.23 cm，高 5.9 cm | 金属外壳 | 黑色机身，金色顶部 | `photos/battery.jpg` |
| 2 | 小包餐巾纸（未拆封）<br>Pocket tissue pack (sealed) | 1 | 长 7.3 cm，宽 5.4 cm，厚 2 cm | 纸巾，塑料包装 | 蓝色 | `photos/tissue.jpg` |
| 3 | 纸牌盒<br>Playing-card box | 1 | 长 9 cm，宽 5.8 cm，厚 1.8 cm | 纸质 | 白色为主，带蓝、红色印刷图案 | `photos/card_box.jpg` |
| 4 | 纯色小胶带（红色）<br>Solid-color tape roll (red) | 1 | 外径 9 cm，内径 2.6 cm，宽 2 cm | 缎面丝带卷，纸质卷芯 | 红色 | `photos/tape_red.jpg` |
| 5 | 纯色毛巾（白色）<br>Solid-color towel (white) | 1 | 400 × 300 mm | 纯棉 | 白色 | `photos/towel_white.jpg` |
| 6 | 棕色收纳盒<br>Brown storage box | 1 | 长 25 cm，宽 18 cm，高 7.5 cm（敞口） | 瓦楞纸板 | 棕色 | `photos/box_brown.jpg` |

### 3. 任务执行步骤 / Task execution steps

1. 机械臂移动至观察位，识别毛巾、毛巾近侧两角及收纳盒的位置。
   Move to the observation pose; locate the towel, its two near corners and the storage box.
2. 双臂分别对准毛巾近侧边的两个角，下探至桌面后夹住。
   Each arm aligns with one corner of the towel's near edge, lowers to the table and grips it.
3. 双臂提起布角，向上并朝远侧掀起毛巾，使其离开下方物品，再同持毛巾移动至桌面一侧放下。
   Lift the corners up and toward the far side to pull the towel off the items, then carry it with both arms to one side of the table and lay it down.
4. 识别露出的物品，由距离较近的一侧机械臂对准并抓取下一件物品。
   Identify the uncovered items; the nearer arm aligns with and grasps the next item.
5. 抬起物品，越过盒壁放入收纳盒中。
   Lift the item over the box wall and place it into the storage box.
6. 重复步骤 4–5，直至全部物品放入收纳盒，机械臂复位。
   Repeat steps 4–5 until all items are in the box, then return to the home position.

**原子动作拆解 / Atomic-action breakdown**

| 步 | 原子动作 | 执行臂 | 动作说明 | 物理介质 | 精度要求 | 精度修正 |
|---|---|---|---|---|---|---|
| 1 | **M1** Move_Free | 双臂 / both | 移动至观察位，识别毛巾覆盖区域、毛巾近侧两角及收纳盒位置 | 开阔空间 | 末端到位误差 < 1 cm | 到位后静止再取图 |
| 2 | **M3** Align_Coarse | 双臂 / both | 双臂夹爪分别对准毛巾近侧边的两个角 | 覆盖在物品上的柔性布料 | 中心偏差 ≤ 2 cm | 用相机检测毛巾轮廓与角点 |
| 3 | **F1** Touch_Detect | 双臂 / both | 夹爪下探至桌面，检测到接触即停止，随后夹住布角 | 薄布料覆盖在桌面上 | 触桌后回抬 ≤ 3 mm 再夹合 | 电流阈值触发停止，防止压桌 |
| 4 | **D1** Soft_Pull_Open | 双臂 / both | 双臂提起布角，向上并朝远侧掀起毛巾，使其完全离开下方物品 | 柔性布料 | 掀起过程中不带动下方物品 | 相机检测物品位置变化，带动物品则放慢提起速度 |
| 5 | **C1** Dual_Hold_Move | 双臂 / both | 双臂同持毛巾移动至桌面一侧空白区域 | 柔性布料 | 移动过程中毛巾不脱落 | 两夹爪同步运动 |
| 6 | **P2** Place_Coarse | 双臂 / both | 下放并松开毛巾，将其放置在桌面一侧 | 布料置于桌面 | 毛巾不覆盖物品与收纳盒 | 相机复检 |
| 7 | **M3** Align_Coarse | 近侧臂 / nearer arm | 识别露出的物品，夹爪对准当前物品 | 开阔空间 | 中心偏差 ≤ 2 cm | 手眼相机二次定位修正 |
| 8 | **G1** Grasp_Rigid_Easy | 同上 / same | 抓取纸牌盒、小包纸巾（长方体）与胶带（平放的圆环） | 规则形状物体（纸盒、软包装、胶带卷） | 夹持物体中段；胶带从上方夹持外圈并过圆心 | 软包装易变形，夹持电流设上限 |
| 9 | **G2** Grasp_Rigid_Hard | 同上 / same | 抓取电池（表面光滑、反光的金属圆柱体） | 易滑金属圆柱体 | 沿电池长轴中部夹持，偏差 ≤ 5 mm | 夹爪电流确认夹持；滑落则重新定位后再抓 |
| 10 | **M2** Move_Obstacle | 同上 / same | 抬起物品，越过收纳盒盒壁移动至盒内上方 | 障碍物附近空间（盒壁） | 物品底部高于盒壁 ≥ 3 cm | 依据深度图测得的盒壁高度规划轨迹 |
| 11 | **P2** Place_Coarse | 同上 / same | 下降至盒内后松开夹爪，将物品放入收纳盒，抬臂退出 | 物品置于盒内 | 物品整体位于盒内（容差 > 2 cm） | 相机复检，未入盒则重新执行步骤 7–11 |

循环：步骤 7–11 对每件物品重复执行；纸牌盒、小包纸巾、胶带用步骤 8，电池用步骤 9

**泛化能力 / Generalization**

- 位置泛化：物品在毛巾下的摆放位置随机；毛巾覆盖位置与朝向可调整；收纳盒位置可调整
- 人为干扰：掀开后人为挪动待抓物品；将已放入盒中的物品取回桌面；挪动收纳盒
- 视觉与背景：更换毛巾颜色（使用粉色毛巾）；更换不同颜色的胶带及不同外观的纸牌盒与纸巾；更换桌面背景颜色与光照

**作业空间与安全 / Workspace and safety**：全部操作在标准操作台作业空间内完成；布料无安全风险；下探动作设电流限位；电池完好无破损

### 4. 任务执行视频 / Execution video

仿真执行视频（头部相机第一视角） / Simulation execution video (head camera, first-person view)

- 视频 / Video：`videos/D4_uncover_and_store.mp4`
- 运行记录 / Run log：`videos/D4_uncover_and_store.json`

仿真中机器人双臂掀开毛巾，并将露出的 4 件物品全部放入收纳盒，成功判定通过。

In simulation, both arms lift the towel off the items and the four uncovered items are all placed into the storage box; the success check passes.

---

## D5（困难 / Challenging）：按色序对折毛巾一次并入盒
## Color-Sequenced Single-Fold Towel Storage

### 1. 任务描述 / Task description

桌面上平铺白色和粉色两条毛巾，旁边放置棕色收纳盒及颜色顺序提示纸。机器人从上到下读取色条，按色序逐条处理毛巾。每条毛巾对折一次，放进现有收纳盒并松爪，再处理下一种颜色。松爪后整条毛巾留在盒内，允许布料随盒壁自然弯曲。

A white and a pink towel start flat on the table next to a brown storage box and a color-sequence card. Read the card from top to bottom and handle the towels one at a time in that order. Fold each towel in half once, place it in the existing box and release it before handling the next color. The entire towel stays inside after release and may bend naturally against the box walls.

### 2. 道具列表 / Required objects and props

| 序号 | 名称 / Name | 数量 | 尺寸 / Size | 材质 / Material | 颜色 / Color | 照片 / Photo |
|---|---|---|---|---|---|---|
| 1 | 纯色毛巾（白色）<br>Solid-color towel (white) | 1 | 400 × 300 mm | 纯棉 | 白色 | `photos/towel_white.jpg` |
| 2 | 纯色毛巾（粉色）<br>Solid-color towel (pink) | 1 | 400 × 300 mm | 纯棉 | 粉色 | `photos/towel_pink.jpg` |
| 3 | 棕色收纳盒<br>Brown storage box | 1 | 长 25 cm，宽 18 cm，高 7.5 cm（敞口） | 瓦楞纸板 | 棕色 | `photos/box_brown.jpg` |
| 4 | 颜色顺序提示纸（毛巾）<br>Color-sequence card (towels) | 1 | — | 纸质（打印） | 自上而下：白、粉 | `photos/毛巾颜色顺序.png` |

### 3. 任务执行步骤 / Task execution steps

1. 移动至观察位，按提示纸色条从上到下读取毛巾顺序，定位毛巾与收纳盒。
   Move to the observation pose, read the towel colors from top to bottom and locate the towels and the box.
2. 双臂夹住当前毛巾的一对相邻布角，提起并翻至对侧，在桌面完成一次对折。
   Use both arms to grip two adjacent corners of the current towel and fold them over once on the table.
3. 重新夹住折好的两层，将毛巾送入盒内。允许布料随盒壁自然弯曲。
   Regrasp both layers of the folded towel and place it in the box, allowing it to bend naturally against the walls.
4. 松爪后复核整条毛巾已留在盒内，再按色序处理下一条。
   After release, verify that the entire towel remains in the box, then continue with the next color.

**原子动作拆解 / Atomic-action breakdown**

| 步 | 原子动作 | 执行臂 | 动作说明 | 物理介质 | 精度要求 | 精度修正 |
|---|---|---|---|---|---|---|
| 1 | **M1** Move_Free | 双臂 / both | 移动至观察位，读取色卡并定位平铺毛巾及收纳盒 | 开阔空间 | 色条顺序和各物体清晰可见 | 到位后采集图像 |
| 2 | **M3** Align_Coarse | 双臂 / both | 对准当前颜色毛巾的一对相邻布角 | 平铺柔性布料 | 双爪可接近布角 | 根据相机画面修正落点 |
| 3 | **F1** Touch_Detect | 双臂 / both | 夹爪下探，检测接触并夹住布角 | 布料与桌面接触 | 轻触布料 | 依据接触反馈限制下探 |
| 4 | **D3** Cloth_Fold_Unfold | 双臂 / both | 翻转所夹的一侧，在桌面完成一次对折并松手 | 柔性布料 | 完成一次对折 | 通过相机复核折叠状态 |
| 5 | **C1** Dual_Hold_Move | 双臂 / both | 夹住折好毛巾的两层并提起 | 折好的柔性布料 | 搬运时保持夹持 | 通过相机和夹爪反馈确认抓持 |
| 6 | **M2** Move_Obstacle | 单臂或双臂 / one or both | 持毛巾越过盒壁，将折边送入收纳盒 | 盒壁附近的柔性布料 | 通过盒口 | 根据相机反馈调整接近方向 |
| 7 | **P2** Place_Coarse | 单臂或双臂 / one or both | 把毛巾外缘收进盒内，松爪后抬臂退出 | 盒内柔性布料 | 整条毛巾留在盒内，允许沿盒壁自然弯曲 | 松爪后复核是否全部入盒 |

循环：步骤 2–7 按提示纸颜色顺序逐条执行，当前毛巾入盒后再处理下一条

**泛化能力 / Generalization**

- 位置泛化：两条毛巾以平铺状态起始，位置可调整；收纳盒与提示纸位置可调整
- 人为干扰：当前毛巾对折完成且夹爪离开后、入盒前，裁判可掀开上层。机器人恢复这一折，再入盒并继续色序。
- 视觉与背景：可更换桌面背景，对相似物干扰仍按色卡选取毛巾。

**作业空间与安全 / Workspace and safety**：全部操作在标准操作台作业空间内完成；布料下探和收纳动作采用接触反馈。

### 4. 任务执行视频 / Execution video

MuJoCo 脚本场景演示（头部相机第一视角） / Scripted MuJoCo scene demonstration (head camera)

- 视频 / Video：`videos/D5_towel_folding.mp4`
- 运行记录 / Run log：`videos/D5_towel_folding.json`

MuJoCo 脚本场景演示从上到下读取白、粉色条，依次展示每条毛巾的一次对折、入盒操作和松爪复核。

The scripted MuJoCo demonstration reads the white and pink bars from top to bottom and shows the single fold, box-placement motion and post-release check for each towel in order.
