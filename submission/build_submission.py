import json, sys

NAMES = {"M1": "Move_Free", "M2": "Move_Obstacle", "M3": "Align_Coarse", "G1": "Grasp_Rigid_Easy",
         "G2": "Grasp_Rigid_Hard", "P1": "Release_Free", "P2": "Place_Coarse", "P3": "Place_Stack",
         "F1": "Touch_Detect", "D1": "Soft_Pull_Open", "C1": "Dual_Hold_Move", "C2": "Dual_Handover", "D3": "Cloth_Fold_Unfold"}


def acts(rows):
    out = []
    for i, (aid, arm, desc, med, tol, corr) in enumerate(rows, 1):
        out.append({"step": i, "action_id": aid, "action_name": NAMES[aid], "arm": arm, "description": desc,
                    "physical_medium": med, "precision_correction": {"tolerance": tol, "correction": corr}})
    return out


def distinct(a):
    seen = []
    for x in a:
        if x["action_id"] not in seen:
            seen.append(x["action_id"])
    return seen


def prop(no, zh, en, qty, size, mat, color, photo):
    return {"no": no, "name_zh": zh, "name_en": en, "qty": qty, "size": size, "material": mat,
            "color": color, "photo": photo}


# ---- shared props -------------------------------------------------------
def tapes(start):
    return [prop(start + i, f"纯色小胶带（{c}）", f"Solid-color tape roll ({e})", 1,
                 f"外径 9 cm，内径 2.6 cm，宽 {w} cm", "缎面丝带卷，纸质卷芯", c, f"photos/tape_{f}.jpg")
            for i, (c, e, f, w) in enumerate([("红色", "red", "red", "2"), ("黑色", "black", "black", "2"),
                                              ("土黄色", "dirty yellow", "dirty_yellow", "2"),
                                              ("紫色", "purple", "purple", "2.5")])]

BOX = lambda no: prop(no, "棕色收纳盒", "Brown storage box", 1, "长 25 cm，宽 18 cm，高 7.5 cm（敞口）",
                      "瓦楞纸板", "棕色", "photos/box_brown.jpg")
CARD4 = "—"
CARD_TAPE = lambda no: prop(no, "颜色顺序提示纸（胶带）", "Color-sequence card (tapes)", 1, CARD4, "纸质（打印）",
                            "自上而下：红、黑、土黄、紫", "photos/胶带颜色顺序.png")
CARD_CUBE = lambda no: prop(no, "颜色顺序提示纸（小方块）", "Color-sequence card (cubes)", 1, CARD4, "纸质（打印）",
                            "自上而下：红、黄、绿、蓝", "photos/小方块颜色顺序.png")
PLATES = lambda start: [
    prop(start, "盘子（蓝色）", "Plate (blue)", 1, "口径 18 cm，高 1.2 cm", "纸质（纸盘）", "蓝色", "photos/plate_blue.jpg"),
    prop(start + 1, "盘子（红色）", "Plate (red)", 1, "口径 18 cm，高 1.2 cm", "纸质（纸盘）", "红色", "photos/plate_red.jpg"),
    prop(start + 2, "盘子（黄色）", "Plate (yellow)", 1, "口径 18 cm，高 1.2 cm", "纸质（纸盘）", "黄色", "photos/plate_yellow.jpg")]
BATTERY = lambda no: prop(no, "电池", "Battery", 1, "1 号电池，近圆柱体，直径 3.23 cm，高 5.9 cm", "金属外壳",
                          "黑色机身，金色顶部", "photos/battery.jpg")
BOTTLE = lambda no: prop(no, "饮料瓶（空瓶）", "Beverage bottle (empty)", 1, "容量 220 g，直径 5 cm，高 14.5 cm",
                         "塑料", "白色（瓶身带绿色印刷图案）", "photos/bottle.jpg")
CARDBOX = lambda no: prop(no, "纸牌盒", "Playing-card box", 1, "长 9 cm，宽 5.8 cm，厚 1.8 cm", "纸质", "白色为主，带蓝、红色印刷图案",
                          "photos/card_box.jpg")
TISSUE = lambda no: prop(no, "小包餐巾纸（未拆封）", "Pocket tissue pack (sealed)", 1, "长 7.3 cm，宽 5.4 cm，厚 2 cm",
                         "纸巾，塑料包装", "蓝色", "photos/tissue.jpg")

SAFE = "全部操作在标准操作台作业空间内完成；"

demos = []

# ---- D1 -----------------------------------------------------------------
a1 = acts([
    ("M1", "双臂 / both", "移动至桌面上方观察位，识别提示纸色条顺序及各胶带、收纳盒位置", "开阔空间",
     "末端到位误差 < 1 cm", "到位后静止再取图"),
    ("M3", "近侧臂 / nearer arm", "夹爪移动至当前目标颜色胶带正上方", "开阔空间",
     "中心偏差 ≤ 2 cm", "手眼相机二次定位修正"),
    ("G1", "同上 / same", "从上方夹持平放胶带的外圈", "圆环形刚体（平放的胶带卷）",
     "夹持位置过胶带圆心，偏差 ≤ 1 cm", "夹爪电流达到阈值确认夹持；未夹住则重新定位后再抓"),
    ("M2", "同上 / same", "抬起胶带，越过收纳盒盒壁移动至盒内上方", "障碍物附近空间（盒壁）",
     "胶带底部高于盒壁 ≥ 3 cm", "依据深度图测得的盒壁高度规划轨迹"),
    ("F1", "同上 / same", "在盒内缓慢下降，检测到胶带触底即停止", "胶带与盒底接触",
     "触底后继续下压 < 5 mm", "电流阈值触发停止"),
    ("P2", "同上 / same", "张开夹爪，将胶带留在盒内后抬臂退出", "刚体置于盒底",
     "胶带整体位于盒内（容差 > 2 cm）", "相机复检，未入盒则重新执行步骤 2–6"),
])
demos.append({
    "demo_id": "D1", "difficulty_level": "简单 / Easy",
    "name_zh": "按色序拣选胶带装盒", "name_en": "Color-Sequence Tape Pick-and-Place",
    "task_description": {
        "zh": "桌面上散放红、黑、土黄、紫四个纯色小胶带，旁边放置一个棕色收纳盒和一张颜色顺序提示纸，纸上自上而下排列若干颜色条。机器人识别提示纸上颜色条自上而下的顺序，以此确定胶带的拾取顺序，并按该顺序依次将对应颜色的胶带从桌面拿起，放入收纳盒中。",
        "en": "Four solid-color tape rolls (red, black, dirty yellow, purple) are scattered on the table, next to a brown storage box and a color-sequence card showing color bars from top to bottom. The robot reads the top-to-bottom order of the color bars to determine the picking order, then picks up the tape of each color in that order and places it into the storage box."},
    "props": tapes(1) + [BOX(5), CARD_TAPE(6)],
    "execution_steps": {
        "zh": ["机械臂移动至观察位，识别提示纸上颜色条自上而下的顺序，以及各胶带与收纳盒的位置。",
               "按顺序确定当前目标颜色，由距离较近的一侧机械臂对准该颜色的胶带。",
               "夹爪下降并夹持胶带。",
               "抬起胶带，越过盒壁移动至收纳盒上方。",
               "下降至盒内，检测到触底后松开夹爪，将胶带放入盒中。",
               "重复步骤 2–5，直至提示纸上的颜色全部完成，机械臂复位。"],
        "en": ["Move to the observation pose; read the top-to-bottom order of the color bars and locate the tapes and the box.",
               "Take the next color in the order; the nearer arm aligns with the tape of that color.",
               "Lower the gripper and grasp the tape.",
               "Lift the tape over the box wall to above the box.",
               "Lower it into the box; on detecting contact with the bottom, open the gripper to place it.",
               "Repeat steps 2–5 until every color on the card is done, then return to the home position."]},
    "atomic_actions": a1, "loop": "步骤 2–6 按提示纸颜色顺序对每个胶带重复执行",
    "distinct_action_ids": distinct(a1),
    "generalization": {
        "position": "胶带在作业区内随机摆放；收纳盒与提示纸位置可调整",
        "human_disturbance": "执行中人为挪动下一个目标胶带；将已放入的胶带取出放回桌面；短暂遮挡相机",
        "visual_background": "更换桌面背景颜色与光照"},
    "workspace_and_safety": SAFE + "道具为轻质胶带与纸质卡片，无尖锐边缘，无液体"})

# ---- D2 -----------------------------------------------------------------
a2 = acts([
    ("M1", "双臂 / both", "移动至观察位，识别各物品类别、位置及三个盘子的颜色与位置", "开阔空间",
     "末端到位误差 < 1 cm", "到位后静止再取图"),
    ("M3", "近侧臂 / nearer arm", "夹爪对准当前待分类物品", "开阔空间",
     "中心偏差 ≤ 2 cm", "手眼相机二次定位修正"),
    ("G1", "同上 / same", "抓取饮料瓶（圆柱体）、纸牌盒与小包餐巾纸（长方体）", "规则形状物体（塑料瓶、纸盒、软包装）",
     "夹持物体中段", "空瓶与软包装易变形，夹持电流设上限"),
    ("G2", "同上 / same", "抓取电池（表面光滑、反光的金属圆柱体）", "易滑金属圆柱体",
     "沿电池长轴中部夹持，偏差 ≤ 5 mm", "夹爪电流确认夹持；滑落则重新定位后再抓"),
    ("F1", "同上 / same", "移至对应颜色盘子上方后下降，检测到物品触及盘面即停止", "物品与盘面接触",
     "触盘后继续下压 < 5 mm", "电流阈值触发停止"),
    ("P2", "同上 / same", "张开夹爪，将物品留在盘中后抬臂退出", "物品置于盘内",
     "物品整体位于正确颜色的盘子内（容差 > 2 cm）", "相机复检，放错或落在盘外则重新处理"),
])
demos.append({
    "demo_id": "D2", "difficulty_level": "简单 / Easy",
    "name_zh": "桌面垃圾分类", "name_en": "Tabletop Waste Sorting",
    "task_description": {
        "zh": "桌面上放置三个不同颜色的盘子：蓝色代表可回收垃圾，红色代表有害垃圾，黄色代表其他垃圾。桌面上另摆放多种物品，包括一粒电池（有害垃圾）、一个饮料瓶（可回收垃圾）、一个纸牌盒（可回收垃圾）和一包小包餐巾纸（其他垃圾）。机器人识别桌面上各物品所属的垃圾类别，逐一将其抓取并放入相应颜色的盘子中。",
        "en": "Three plates of different colors are on the table: blue for recyclable waste, red for hazardous waste and yellow for other waste. Several items are also on the table: a battery (hazardous), a beverage bottle (recyclable), a playing-card box (recyclable) and a pocket tissue pack (other waste). The robot identifies the waste category of each item, then picks the items up one by one and places each onto the plate of the matching color."},
    "props": [BATTERY(1), BOTTLE(2), CARDBOX(3), TISSUE(4)] + PLATES(5),
    "execution_steps": {
        "zh": ["机械臂移动至观察位，识别各物品的类别与位置，以及三个盘子的颜色与位置。",
               "选定下一件物品，由距离较近的一侧机械臂对准该物品。",
               "夹爪下降并抓取物品。",
               "抬起物品，移动至对应颜色盘子的上方。",
               "下降至盘面，检测到接触后松开夹爪，将物品放入盘中。",
               "重复步骤 2–5，直至桌面物品全部分类完毕，机械臂复位。"],
        "en": ["Move to the observation pose; identify the category and position of each item and the color and position of the three plates.",
               "Select the next item; the nearer arm aligns with it.",
               "Lower the gripper and grasp the item.",
               "Lift the item and move it above the plate of the matching color.",
               "Lower it onto the plate; on detecting contact, open the gripper to place it.",
               "Repeat steps 2–5 until all items are sorted, then return to the home position."]},
    "atomic_actions": a2, "loop": "步骤 2–6 对每件物品重复执行；饮料瓶、纸牌盒、餐巾纸用步骤 3，电池用步骤 4",
    "distinct_action_ids": distinct(a2),
    "generalization": {
        "position": "物品在作业区内随机摆放；三个盘子的位置与左右顺序可调整",
        "human_disturbance": "执行中人为挪动待抓物品；将已放入盘中的物品取回桌面；挪动盘子",
        "visual_background": "更换不同外观的饮料瓶、纸牌盒与餐巾纸；更换桌面背景颜色与光照"},
    "workspace_and_safety": SAFE + "饮料瓶为空瓶、无液体；电池完好无破损"})

# ---- D3 -----------------------------------------------------------------
CUBES = [prop(1 + i, f"小方块（{c}）", f"Small cube ({e})", 1, "2.5 × 2.5 × 2.5 cm", "泡沫（EVA）", c,
              f"photos/cube_{e.lower()}.png")
         for i, (c, e) in enumerate([("红色", "Red"), ("黄色", "Yellow"), ("绿色", "Green"), ("蓝色", "Blue")])]
TRAY = lambda no: prop(no, "盘子（粉色）", "Plate (pink)", 1, "口径 18 cm，高 1.2 cm", "纸质（纸盘）", "粉色",
                       "photos/plate_pink.jpg")
a3 = acts([
    ("M1", "双臂 / both", "移动至观察位，识别提示纸色条顺序及各小方块、粉色盘子位置", "开阔空间",
     "末端到位误差 < 1 cm", "到位后静止再取图"),
    ("M3", "近侧臂 / nearer arm", "夹爪移动至当前目标颜色小方块正上方", "开阔空间",
     "中心偏差 ≤ 2 cm", "手眼相机二次定位修正"),
    ("G1", "同上 / same", "夹爪与方块侧面平行，从上方夹持小方块", "轻质正方体（泡沫）",
     "夹持位置过方块中心，偏差 ≤ 5 mm", "夹爪电流达到阈值确认夹持；未夹住则重新定位后再抓"),
    ("P2", "同上 / same", "第一个小方块：放入粉色盘子中", "方块置于盘子内",
     "方块整体位于盘子内（容差 > 2 cm）", "相机复检位置"),
    ("M3", "近侧臂 / nearer arm", "之后的小方块：持方块移动至上一个小方块正上方，使两者中心对齐", "开阔空间（方块塔上方）",
     "与下层方块中心偏差 ≤ 5 mm，棱边方向偏差 ≤ 10°", "以相机检测的塔顶方块中心与朝向为目标修正"),
    ("F1", "同上 / same", "缓慢下降，检测到方块接触下层方块即停止", "方块与下层方块接触",
     "接触后继续下压 < 3 mm", "电流阈值触发停止"),
    ("P3", "同上 / same", "张开夹爪，将方块平稳堆叠在上一个小方块上面后抬臂退出", "刚体垂直堆叠",
     "叠放后与下层中心偏差 ≤ 5 mm，塔体不倾倒", "相机复检，偏移过大则重新抓起堆叠"),
])
demos.append({
    "demo_id": "D3", "difficulty_level": "中等 / Intermediate",
    "name_zh": "按色序堆叠小方块", "name_en": "Color-Sequenced Cube Stacking",
    "task_description": {
        "zh": "桌面中间放置一个粉色盘子，桌面上另放置红、黄、绿、蓝四个不同颜色的小方块和一张颜色顺序提示纸，纸上自上而下排列不同颜色条。机器人识别提示纸上颜色条自上而下的顺序，以此确定小方块的堆叠顺序：第一个小方块抓起后放在盘子中，之后的每个小方块抓起后堆叠在上一个小方块上面。",
        "en": "A pink plate is placed at the center of the table, together with four small cubes of different colors (red, yellow, green, blue) and a color-sequence card showing color bars from top to bottom. The robot reads the top-to-bottom order of the color bars to determine the stacking order: the first cube is picked up and placed on the plate, and each following cube is picked up and stacked on top of the previous one."},
    "props": CUBES + [TRAY(5), CARD_CUBE(6)],
    "execution_steps": {
        "zh": ["机械臂移动至观察位，识别提示纸上颜色条自上而下的顺序，以及各小方块与粉色盘子的位置。",
               "按顺序确定当前目标颜色，由距离较近的一侧机械臂对准并抓取该颜色的小方块。",
               "第一个小方块：将其放入粉色盘子中。",
               "之后的每个小方块：持方块移动至上一个小方块正上方，对准中心后缓慢下降，检测到接触后松开夹爪，完成堆叠。",
               "重复步骤 2–4，直至提示纸上的颜色全部完成，相机复检堆叠顺序，机械臂复位。"],
        "en": ["Move to the observation pose; read the top-to-bottom order of the color bars and locate the cubes and the pink plate.",
               "Take the next color in the order; the nearer arm aligns with and grasps the cube of that color.",
               "First cube: place it in the pink plate.",
               "Each following cube: carry it above the previous cube, align the centers, lower slowly and release on detecting contact to stack it.",
               "Repeat steps 2–4 until every color on the card is done; verify the stacking order with the camera and return to the home position."]},
    "atomic_actions": a3, "loop": "第一个小方块执行步骤 2–4；之后每个小方块执行步骤 2、3、5–7",
    "distinct_action_ids": distinct(a3),
    "generalization": {
        "position": "小方块在作业区内随机摆放，朝向随机；盘子与提示纸位置可调整",
        "human_disturbance": "执行中人为挪动下一个目标小方块；从塔顶取下已堆叠的小方块；轻推盘子使塔体位置偏移",
        "visual_background": "更换桌面背景颜色与光照"},
    "workspace_and_safety": SAFE + "方块为轻质泡沫块，塔高约 10 cm，倒塌无安全风险；无液体"})

# ---- D4 -----------------------------------------------------------------
a4 = acts([
    ("M1", "双臂 / both", "移动至观察位，识别毛巾覆盖区域、毛巾近侧两角及收纳盒位置", "开阔空间",
     "末端到位误差 < 1 cm", "到位后静止再取图"),
    ("M3", "双臂 / both", "双臂夹爪分别对准毛巾近侧边的两个角", "覆盖在物品上的柔性布料",
     "中心偏差 ≤ 2 cm", "用相机检测毛巾轮廓与角点"),
    ("F1", "双臂 / both", "夹爪下探至桌面，检测到接触即停止，随后夹住布角", "薄布料覆盖在桌面上",
     "触桌后回抬 ≤ 3 mm 再夹合", "电流阈值触发停止，防止压桌"),
    ("D1", "双臂 / both", "双臂提起布角，向上并朝远侧掀起毛巾，使其完全离开下方物品", "柔性布料",
     "掀起过程中不带动下方物品", "相机检测物品位置变化，带动物品则放慢提起速度"),
    ("C1", "双臂 / both", "双臂同持毛巾移动至桌面一侧空白区域", "柔性布料",
     "移动过程中毛巾不脱落", "两夹爪同步运动"),
    ("P2", "双臂 / both", "下放并松开毛巾，将其放置在桌面一侧", "布料置于桌面",
     "毛巾不覆盖物品与收纳盒", "相机复检"),
    ("M3", "近侧臂 / nearer arm", "识别露出的物品，夹爪对准当前物品", "开阔空间",
     "中心偏差 ≤ 2 cm", "手眼相机二次定位修正"),
    ("G1", "同上 / same", "抓取纸牌盒、小包纸巾（长方体）与胶带（平放的圆环）", "规则形状物体（纸盒、软包装、胶带卷）",
     "夹持物体中段；胶带从上方夹持外圈并过圆心", "软包装易变形，夹持电流设上限"),
    ("G2", "同上 / same", "抓取电池（表面光滑、反光的金属圆柱体）", "易滑金属圆柱体",
     "沿电池长轴中部夹持，偏差 ≤ 5 mm", "夹爪电流确认夹持；滑落则重新定位后再抓"),
    ("M2", "同上 / same", "抬起物品，越过收纳盒盒壁移动至盒内上方", "障碍物附近空间（盒壁）",
     "物品底部高于盒壁 ≥ 3 cm", "依据深度图测得的盒壁高度规划轨迹"),
    ("P2", "同上 / same", "下降至盒内后松开夹爪，将物品放入收纳盒，抬臂退出", "物品置于盒内",
     "物品整体位于盒内（容差 > 2 cm）", "相机复检，未入盒则重新执行步骤 7–11"),
])
demos.append({
    "demo_id": "D4", "difficulty_level": "中等 / Intermediate",
    "name_zh": "掀开毛巾取物收纳", "name_en": "Uncovering and Storing Items under a Towel",
    "task_description": {
        "zh": "桌面上放置一粒电池、一包小包纸巾、一个纸牌盒和一个胶带四件物品，物品上方平铺盖着一条毛巾，旁边放置一个棕色收纳盒。机器人双臂夹住毛巾的两个角，将毛巾掀开并放到桌面一侧，然后识别露出的物品，逐一将其抓取并放入收纳盒中。",
        "en": "A battery, a pocket tissue pack, a playing-card box and a tape roll are on the table, covered by a towel laid flat over them, next to a brown storage box. The robot grips two corners of the towel with both arms, lifts it off and places it to one side of the table, then identifies the uncovered items and picks them up one by one into the storage box."},
    "props": [BATTERY(1), TISSUE(2), CARDBOX(3), tapes(4)[0],
              prop(5, "纯色毛巾（白色）", "Solid-color towel (white)", 1, "长 72 cm，宽 34 cm", "纯棉", "白色", "photos/towel_white.jpg"),
              BOX(6)],
    "execution_steps": {
        "zh": ["机械臂移动至观察位，识别毛巾、毛巾近侧两角及收纳盒的位置。",
               "双臂分别对准毛巾近侧边的两个角，下探至桌面后夹住。",
               "双臂提起布角，向上并朝远侧掀起毛巾，使其离开下方物品，再同持毛巾移动至桌面一侧放下。",
               "识别露出的物品，由距离较近的一侧机械臂对准并抓取下一件物品。",
               "抬起物品，越过盒壁放入收纳盒中。",
               "重复步骤 4–5，直至全部物品放入收纳盒，机械臂复位。"],
        "en": ["Move to the observation pose; locate the towel, its two near corners and the storage box.",
               "Each arm aligns with one corner of the towel's near edge, lowers to the table and grips it.",
               "Lift the corners up and toward the far side to pull the towel off the items, then carry it with both arms to one side of the table and lay it down.",
               "Identify the uncovered items; the nearer arm aligns with and grasps the next item.",
               "Lift the item over the box wall and place it into the storage box.",
               "Repeat steps 4–5 until all items are in the box, then return to the home position."]},
    "atomic_actions": a4, "loop": "步骤 7–11 对每件物品重复执行；纸牌盒、小包纸巾、胶带用步骤 8，电池用步骤 9",
    "distinct_action_ids": distinct(a4),
    "generalization": {
        "position": "物品在毛巾下的摆放位置随机；毛巾覆盖位置与朝向可调整；收纳盒位置可调整",
        "human_disturbance": "掀开后人为挪动待抓物品；将已放入盒中的物品取回桌面；挪动收纳盒",
        "visual_background": "更换毛巾颜色（使用粉色毛巾）；更换不同颜色的胶带及不同外观的纸牌盒与纸巾；更换桌面背景颜色与光照"},
    "workspace_and_safety": SAFE + "布料无安全风险；下探动作设电流限位；电池完好无破损"})

# ---- D5 -----------------------------------------------------------------
a5 = acts([
    ("M1", "双臂 / both", "移动至观察位，识别提示纸色条顺序、两条毛巾及收纳盒位置", "开阔空间",
     "末端到位误差 < 1 cm", "到位后静止再取图"),
    ("M3", "双臂 / both", "从当前揉皱毛巾的轮廓中选出两个可抓取的角，双臂夹爪分别对准", "揉皱的柔性布料",
     "中心偏差 ≤ 2 cm", "用深度图检测角点；未识别到角点时，先抓起最高处将毛巾提起悬垂，再识别下端角点重新抓取"),
    ("F1", "双臂 / both", "夹爪下探，检测到接触即停止，随后夹住布角", "布料与桌面接触",
     "触桌后回抬 ≤ 3 mm 再夹合", "电流阈值触发停止，防止压桌"),
    ("C1", "双臂 / both", "双臂同持毛巾两角提起，并向两侧拉开，使毛巾悬垂展开", "柔性布料",
     "两夹爪间距 ≈ 所夹毛巾边的长度 − 2 cm", "张力过大（电流升高）即停止外拉"),
    ("D3", "双臂 / both", "铺平：双臂边下降边向机器人方向平移，使毛巾自远侧向近侧平铺在桌面上，夹爪保持夹持近侧两角", "柔性布料",
     "铺平后面积 ≥ 理想面积的 85%", "相机检测褶皱与轮廓，不达标则重新提起铺放"),
    ("D3", "双臂 / both", "第一次对折：双臂提起近侧两角，向远侧移动并放在远侧两角上，松开夹爪", "柔性布料",
     "折后边缘对齐误差 ≤ 3 cm", "放下前用相机比对边缘并微调"),
    ("D3", "双臂 / both", "第二次对折：双臂夹住对折后毛巾左侧边的前、后两角，向右翻折覆盖至右侧边上，形成四折", "柔性布料",
     "折后边缘对齐误差 ≤ 3 cm", "放下前用相机比对边缘并微调"),
    ("C1", "双臂 / both", "双臂分别夹住折好的毛巾两侧，共同提起", "柔性布料（四折后）",
     "搬运过程中毛巾不散开", "两夹爪同步运动，夹持电流保持在设定区间"),
    ("M2", "双臂 / both", "双臂持毛巾越过收纳盒盒壁移动至盒内上方", "障碍物附近空间（盒壁）",
     "毛巾底部高于盒壁 ≥ 3 cm", "依据深度图测得的盒壁高度规划轨迹"),
    ("P2", "双臂 / both", "下降至盒内后松开夹爪，将毛巾放入收纳盒，抬臂退出", "布料置于盒内",
     "毛巾整体位于盒内", "相机复检，未入盒则重新夹取放置"),
])
demos.append({
    "demo_id": "D5", "difficulty_level": "困难 / Challenging",
    "name_zh": "按色序折叠毛巾并收纳", "name_en": "Color-Sequenced Towel Folding and Storage",
    "task_description": {
        "zh": "桌面上放置两条不同颜色的毛巾，初始均为揉皱状态，旁边放置一个棕色收纳盒和一张颜色顺序提示纸，纸上自上而下排列不同颜色条。机器人识别提示纸上颜色条自上而下的顺序，以此确定两条毛巾的操作顺序。对每一条毛巾，机器人首先将其展开铺平，然后对折两次，最后将折好的毛巾拿起放入收纳盒中。",
        "en": "Two towels of different colors lie crumpled on the table, next to a brown storage box and a color-sequence card showing color bars from top to bottom. The robot reads the top-to-bottom order of the color bars to determine the order in which the two towels are handled. For each towel, the robot first spreads it out flat, then folds it in half twice, and finally picks up the folded towel and places it into the storage box."},
    "props": [
        prop(1, "纯色毛巾（白色）", "Solid-color towel (white)", 1, "长 72 cm，宽 34 cm", "纯棉", "白色", "photos/towel_white.jpg"),
        prop(2, "纯色毛巾（粉色）", "Solid-color towel (pink)", 1, "长 72 cm，宽 34 cm", "纯棉", "粉色", "photos/towel_pink.jpg"),
        BOX(3),
        prop(4, "颜色顺序提示纸（毛巾）", "Color-sequence card (towels)", 1,
             "—", "纸质（打印）",
             "自上而下：白、粉", "photos/毛巾颜色顺序.png")],
    "execution_steps": {
        "zh": ["机械臂移动至观察位，识别提示纸上颜色条自上而下的顺序，以及两条毛巾与收纳盒的位置。",
               "按顺序确定当前毛巾，从其轮廓中选出两个角，双臂分别对准并下探夹住。",
               "双臂将毛巾提起并向两侧拉开，使其悬垂展开，再边下降边向机器人方向平移，将毛巾平铺在桌面上。",
               "第一次对折：双臂提起近侧两角，向远侧移动并放在远侧两角上，松开夹爪。",
               "第二次对折：双臂夹住对折后毛巾左侧边的前、后两角，向右翻折覆盖至右侧边上，形成四折。",
               "双臂夹住折好的毛巾两侧将其提起，越过盒壁放入收纳盒中。",
               "按提示纸顺序对第二条毛巾重复步骤 2–6，完成后机械臂复位。"],
        "en": ["Move to the observation pose; read the top-to-bottom order of the color bars and locate the two towels and the box.",
               "Take the current towel in the order; pick two corners from its outline, and each arm aligns with one corner, lowers and grips it.",
               "Lift the towel and pull the arms apart so it hangs open, then lower while moving toward the robot to lay the towel flat on the table.",
               "First fold: lift the two near corners, move them to the far side and lay them on the two far corners, then release.",
               "Second fold: grip the front and back corners of the folded towel's left edge and fold it over onto the right edge, making quarters.",
               "Grip both sides of the folded towel, lift it over the box wall and place it into the storage box.",
               "Repeat steps 2–6 for the second towel in the card's order, then return to the home position."]},
    "atomic_actions": a5, "loop": "步骤 2–10 按提示纸颜色顺序对每条毛巾执行一次",
    "distinct_action_ids": distinct(a5),
    "generalization": {
        "position": "两条毛巾的位置与揉皱形态随机；收纳盒与提示纸位置可调整",
        "human_disturbance": "铺平或折叠过程中人为掀起毛巾一角或拉歪毛巾；放入前挪动收纳盒",
        "visual_background": "更换桌面背景颜色与光照"},
    "workspace_and_safety": SAFE + "布料无安全风险；下探动作设电流限位"})

# ---- simulation execution videos ----------------------------------------------
SIMULATION = {
    "zh": "本提交物中的执行视频来自我队自主搭建的仿真环境。我队根据自行设计的任务场景，以及官方提供的量子1号 Pro "
          "真机参数（官方 SDK 中的机器人 URDF 模型、关节限位与夹爪行程），在 MuJoCo 中分别构建了各任务场景，道具按实物"
          "尺寸与照片建模，并基于该仿真进行任务调试。视频均为机器人头部相机第一视角；每个视频附有对应的运行记录（JSON），"
          "包含成功判定与逐步事件记录。",
    "en": "The execution videos in this submission come from a simulation environment built by our team. Based on the "
          "task scenarios we designed and the official Quanta X1 Pro robot parameters (the robot URDF model, joint limits "
          "and gripper stroke from the official SDK), we built each task scene in MuJoCo, modelled the props from their "
          "measured sizes and photos, and used the simulation to debug the tasks. All videos are from the robot's head "
          "camera (first-person view); each video comes with a run log (JSON) containing the success check and a "
          "step-by-step event record.",
}
VIDEOS = {
    "D1": ("D1_tape_sequence",
           "仿真中机器人读取提示纸色条顺序（红、黑、土黄、紫），并按该顺序将 4 个胶带依次放入收纳盒，成功判定通过。",
           "In simulation, the robot reads the bar order on the card (red, black, dirty yellow, purple) and places the "
           "four tape rolls into the storage box in that order; the success check passes."),
    "D2": ("D2_waste_sorting",
           "仿真中机器人识别 4 件物品的垃圾类别，并将其分别放入对应颜色的盘子（饮料瓶放置后保持直立），成功判定通过。",
           "In simulation, the robot identifies the waste category of the four items and places each on the plate of "
           "the matching colour (the bottle stays upright); the success check passes."),
    "D3": ("D3_cube_stacking",
           "仿真中机器人按提示纸色条顺序（红、黄、绿、蓝）将 4 个小方块逐层堆叠在粉色盘子上，相邻两层中心偏差均不超过 2 mm，"
           "成功判定通过。",
           "In simulation, the robot stacks the four cubes on the pink plate in the card order (red, yellow, green, "
           "blue); the centre offset between adjacent layers is within 2 mm; the success check passes."),
    "D4": ("D4_uncover_and_store",
           "仿真中机器人双臂掀开毛巾，并将露出的 4 件物品全部放入收纳盒，成功判定通过。",
           "In simulation, both arms lift the towel off the items and the four uncovered items are all placed into the "
           "storage box; the success check passes."),
    "D5": ("D5_towel_folding",
           "仿真中机器人读取提示纸色条顺序（白、粉），依次将两条揉皱的毛巾铺平、对折两次并放入收纳盒。白色毛巾约 91% "
           "位于盒内；粉色毛巾叠放在白色毛巾上方，约 79% 位于盒内，两端部分超出盒沿（仿真中布料不可压缩，折叠后长约 "
           "36 cm，收纳盒长 25 cm）。",
           "In simulation, the robot reads the card order (white, pink), then spreads each crumpled towel flat, folds it "
           "twice and places it into the storage box. About 91% of the white towel lies inside the box; the pink towel "
           "rests on top of it with about 79% inside the box and both ends partly over the rim (the simulated cloth "
           "cannot be compressed; the folded towel is about 36 cm long and the box 25 cm)."),
}
for x in demos:
    if x["demo_id"] in VIDEOS:
        stem, zh, en = VIDEOS[x["demo_id"]]
        x["video"] = {"type": "仿真执行视频（头部相机第一视角） / Simulation execution video (head camera, first-person view)",
                      "file": f"videos/{stem}.mp4", "run_log": f"videos/{stem}.json",
                      "description": {"zh": zh, "en": en}}

d = {"competition": "具亮计划全球具身智能黑客松【深圳站】 / BRIGHT 2026 Embodied Agent Hackathon — Shenzhen",
     "team": {"name": "石大极客队", "contact_email": "zhengh0517@qq.com", "members": [
         {"role": "组长 / Leader", "name": "郑好", "phone": "19853228572"},
         {"role": "组员 / Member", "name": "罗道斌", "phone": "15264356086"},
         {"role": "组员 / Member", "name": "李泽轩", "phone": "13181333701"}]},
     "demo_count": len(demos), "simulation": SIMULATION, "demos": demos}
json.dump(d, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("written", len(demos))
