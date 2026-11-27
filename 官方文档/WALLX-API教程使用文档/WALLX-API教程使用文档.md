# WALLX\-API教程使用文档

# 一、Wallx\-API 接口使用说明



这份文档给选手开箱使用。本体按实机写：量子 1 号 Pro 用 quanta\_x1\_pro/gripper\-g 或 quanta\_x1\_pro/gripper\-h，桌面主从用 teletwin\_desktop/gripper\-g 或 teletwin\_desktop/gripper\-h。左右臂状态必传，按这条做 zero\-shot，不另做微调。头、升降、底盘状态可以随请求一起发（可选）；不需要服务端返回这三项动作时，用 return\_body 关掉。



请求链接

```JSON
URL: wss://maas-api.x2robot.com/v1/vla/wallx
Key: <WALLX_API_KEY>
```

**请求需要私钥 key：**请发送邮件至 [wallxapi@x2robot\.com](mailto:wallxapi@x2robot.com) 申请 API Key，邮件标题建议写「Wall\-X API Key 申请 \- 姓名 \- 机构」，并在正文中填写以下信息：

1. 姓名：真实姓名

2. 电话：便于联系的手机号码

3. 机构：所在学校、实验室或公司全称

4. 学历：例如本科在读、硕士、博士

5. 职业：例如学生、研究员、算法工程师

6. Google Scholar：个人主页链接（没有可填「无」）

7. GitHub 主页：个人主页链接

8. 技术博客：个人博客、知乎、CSDN 等链接（没有可填「无」）

9. 测试环境：真机或仿真；仿真请注明使用的仿真平台

10. 测试本体：例如桌面双臂主从 TeleTwin Desktop（G / H 夹爪）、量子一号 Pro 真机（G / H 夹爪）





目前 API 支持的本体如下：

|**实机**|**`embodiment`**|**夹爪范围**|
|---|---|---|
|桌面主从，G 夹爪|`teletwin_desktop/gripper-g`|`[0, 1.526]`|
|桌面主从，H 夹爪|`teletwin_desktop/gripper-h`|`[0, 4.6]`|
|量子1号Pro，G 夹爪|`quanta_x1_pro` 或 `quanta_x1_pro/gripper-g`|`[0, 1.526]`|
|量子1号Pro，H 夹爪|`quanta_x1_pro/gripper-h`|`[0, 4.6]`|
|YAM 双臂|`yam`||
|AgileX（松灵）双臂|`agilex`||
|Franka 单臂|`franka`||



## 1\.  桌面主从机器：TeleTwin Desktop

### （1）同步推理模式

`teletwin_desktop` 的桌面主从用双臂做 zero\-shot。状态只有左右臂。成功响应只有 `embodiment` 和 `actions`，里面是两只手臂未来的主臂目标。



```Python
*import os*
*from* pathlib *import* Path

*import* msgpack
*import* msgpack_numpy
*import* websockets.sync.client

msgpack_numpy.patch()


def jpeg_bytes(path: str) -> bytes:
    return Path(path).read_bytes()  # 直接发 JPEG 字节；也可以改成 Base64 字符串


payload = {
    "embodiment": "teletwin_desktop/gripper-g",
    "normalization": "provided",
    "instruction": "folding clothes",
    "observation": {
        "images": {
            "front": jpeg_bytes("front.jpg"),
            "left_wrist": jpeg_bytes("left_wrist.jpg"),
            "right_wrist": jpeg_bytes("right_wrist.jpg"),
        },
        "state": {
            "left_ee": {
                "position": [0.2905, 0.0224, 0.3754],
                "rotation_rpy": [0.2968, -0.3565, -0.1049],
                "gripper": 0.107,
            },
            "right_ee": {
                "position": [0.2825, -0.0510, 0.3906],
                "rotation_rpy": [0.0270, -0.5094, -0.3716],
                "gripper": 0.119,
            },
        },
    },
}

*with* websockets.sync.client.connect(
    "wss://maas-api.x2robot.com/v1/vla/wallx", additional_headers={"Authorization": "Bearer " + os.environ["WALLX_API_KEY"]}, max_size=None, open_timeout=30
) *as* ws:
    metadata = msgpack.unpackb(ws.recv())
    *assert* metadata["model"] == "wall-x"
    *assert* metadata["model_version"] == "2610-dualhead-v2"
    ws.send(msgpack.packb(payload))
    response = msgpack.unpackb(ws.recv())
    *if* isinstance(response, dict) and "error" in response:
        err = response["error"]
        *raise* RuntimeError(f"{err['code']}: {err['message']}")

print(response["embodiment"])
left = response["actions"]["left_ee"]
print(left["position"][0])         *# 第 1 帧 xyz*
print(left["rotation_rpy"][0])
print(left["gripper"][0])
```

默认是裸vla模型，如果你想结合 agent 来使用，可以设置 use\_agent  为 True：

```JSON
payload = {
    "use_agent": true,
**}**
```



API 的返回如下：同一下标是同一帧。下面只写出前 2 帧。

```JSON

{
  "embodiment": "teletwin_desktop/gripper-g",
  "actions": {
    "left_ee": {
      "position": [[0.3003, 0.0232, 0.3729], [0.3011, 0.0238, 0.3724]],
      "rotation_rpy": [[0.3000, -0.4012, -0.0879], [0.3012, -0.4020, -0.0861]],
      "gripper": [0.1044, 0.1040]
    },
    "right_ee": {
      "position": [[0.2825, -0.0510, 0.3906], [0.2826, -0.0508, 0.3904]],
      "rotation_rpy": [[0.0270, -0.5094, -0.3716], [0.0272, -0.5090, -0.3710]],
      "gripper": [0.1188, 0.1186]
    }
  }
}
```



### （2）RTC异步推理模式

RTC 用来把前后两次预测接上。机器人还在执行上一轮已经发出的帧时，新的一次预测要从这些帧后面继续，两条轨迹才不会在衔接处岔开。



`teletwin_desktop` 的桌面主从按下面的循环做。相邻两帧间隔 33\.7 毫秒。每一轮只下发 6 帧，大约 0\.2 秒，然后用新的图像和状态再请求。



1. 第一帧按第 1 节发。请求里不要写 `use_rtc`、`inference_delay`、`prev_action_chunk`。此时还没有上一轮轨迹。

2. 拿到 `actions` 后，下发下标 `0` 到 `5`。左右臂同一下标一起执行。这 32 帧先留着。

3. 下发满 6 帧后发下一帧。这一帧写三个字段：

    - `use_rtc` 设为 `true`。

    - `inference_delay` 填这一轮开头还要继续执行的帧数。取整数 1、2、3 或 4。桌面主从用 4。写成 5 或 6 会返回 `rtc_delay_exceeds_training`。6 是每轮下发的帧数，不是这个字段。

    - `prev_action_chunk` 用上一轮的 `actions` 改出来。结构相同：左右臂都要有 `position`、`rotation_rpy`、`gripper`，至少 2 帧。

4. 新的 `actions` 再从下标 `0` 取 6 帧下发，然后重复第 3 步。每次 `prev_action_chunk` 都来自刚刚拿到的那一份 `actions`。

`prev_action_chunk` 这样改。上一轮左夹爪如果是：



```Plain Text
[0.10, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, ...]
  0     1     2     3     4     5     6     7
```



前 6 帧已经下发，对应 `0.10` 到 `0.15`。放进下一次请求时保留第 0 帧，再接上下标 6 之后的帧：



```Plain Text
[0.10, 0.16, 0.17, ...]
```



服务丢掉收到的第 0 帧，所以 `0.10` 必须留在数组里。钉在新预测开头的是 `0.16` 往后这些还没执行的帧。`position` 和 `rotation_rpy` 按同一个下标切。rtc\_mode、num\_flow\_steps 可选，不写时服务端按 training\_time 处理。成功响应仍然只有 `embodiment` 和 `actions`。



下面把第 1 节的第一帧和第 3 步的下一帧连在一起。图像和状态换成这一时刻的实测。



```Python
*import os*
*from* pathlib *import* Path

*import* msgpack
*import* msgpack_numpy
*import* websockets.sync.client

msgpack_numpy.patch()

EXECUTED = 6   *# 每一轮下发给机器人的帧数*
DELAY = 4      *# inference_delay，只能是 1、2、3、4*


def jpeg_bytes(path: str) -> bytes:
    return Path(path).read_bytes()  # 直接发 JPEG 字节；也可以改成 Base64 字符串


def observe(*instruction*: str) -> dict:
    return {
        "embodiment": "teletwin_desktop/gripper-g",
        "normalization": "provided",
        "instruction": instruction,
        "observation": {
            "images": {
                "front": jpeg_bytes("front.jpg"),
                "left_wrist": jpeg_bytes("left_wrist.jpg"),
                "right_wrist": jpeg_bytes("right_wrist.jpg"),
            },
            "state": {
                "left_ee": {
                    "position": [0.3003, 0.0232, 0.3729],
                    "rotation_rpy": [0.3000, -0.4012, -0.0879],
                    "gripper": 0.104,
                },
                "right_ee": {
                    "position": [0.2825, -0.0510, 0.3906],
                    "rotation_rpy": [0.0270, -0.5094, -0.3716],
                    "gripper": 0.119,
                },
            },
        },
    }


def shift_chunk(*actions*: dict, *executed*: int = EXECUTED) -> dict:
    *# 保留第 0 帧，接上还没下发的帧（下标 executed 往后）。*
    chunk = {}
    *for* arm, block *in* actions.items():
        chunk[arm] = {
            key: [frames[0], *frames[executed:]]
            *for* key, frames *in* block.items()
        }
    *return* chunk


def ask(*ws*, *payload*: dict) -> dict:
    ws.send(msgpack.packb(payload))
    response = msgpack.unpackb(ws.recv())
    *if* isinstance(response, dict) and "error" in response:
        err = response["error"]
        *raise* RuntimeError(f"{err['code']}: {err['message']}")
    *return* response


*with* websockets.sync.client.connect(
    "wss://maas-api.x2robot.com/v1/vla/wallx", additional_headers={"Authorization": "Bearer " + os.environ["WALLX_API_KEY"]}, max_size=None, open_timeout=30
) *as* ws:
    metadata = msgpack.unpackb(ws.recv())
    *assert* metadata["model"] == "wall-x"
    *assert* metadata["model_version"] == "2610-dualhead-v2"

    *# 第 1 步：第一帧没有上一轮轨迹。*
    first = ask(ws, observe("folding clothes"))
    *# 第 2 步：下发 first["actions"] 的下标 0 到 5。这里用新的图像和状态继续。*

    *# 第 3 步：下一帧打开 RTC。*
    nxt = observe("folding clothes")
    nxt["use_rtc"] = True
    nxt["inference_delay"] = DELAY
    nxt["prev_action_chunk"] = shift_chunk(first["actions"])
    second = ask(ws, nxt)
    *# 第 4 步：下发 second["actions"] 的下标 0 到 5，再用 second["actions"] 重复第 3 步。*

print(second["embodiment"])
print(second["actions"]["left_ee"]["position"][0])
```





## 2\.  量子1号 Pro：Quanta\_X1\_Pro

目前量子 1 号的头、升降、底盘动作没有充分测试，建议只用双臂操作（请求里可以带这三项状态，用 return\_body 关掉对应动作），请求接口与 桌面主从机器 TeleTwin Desktop 一致。请求的信息中，本体信息修改为：

```JSON
"embodiment": "quanta_x1_pro/gripper-g",
```



例如

```Python

payload = {
    "embodiment": "quanta_x1_pro/gripper-g",
    "normalization": "provided",
    "instruction": "folding clothes",
    "observation": {
        "images": {
            "front": jpeg_bytes("front.jpg"),
            "left_wrist": jpeg_bytes("left_wrist.jpg"),
            "right_wrist": jpeg_bytes("right_wrist.jpg"),
        },
        "state": {
            "left_ee": {
                "position": [0.2905, 0.0224, 0.3754],
                "rotation_rpy": [0.2968, -0.3565, -0.1049],
                "gripper": 0.107,
            },
            "right_ee": {
                "position": [0.2825, -0.0510, 0.3906],
                "rotation_rpy": [0.0270, -0.5094, -0.3716],
                "gripper": 0.119,
            },
        },
    },
}
```





## YAM 和 AgileX



YAM 和 AgileX 都是三路相机、左右双臂，入参和上面的桌面主从相同。只需替换公开本体名，并把左右夹爪值限制在 `[0, 1.0]`：



```Python
# YAM
payload["embodiment"] = "yam"

# 或 AgileX（松灵）
payload["embodiment"] = "agilex"
```



两者的响应均包含 `actions.left_ee` 和 `actions.right_ee`，`output_source` 为 `master`，`valid_rows` 为 `31`；支持 RTC 和 history。



## 4\. Franka



Franka 是单右臂本体，只传正面和右腕两路相机。不要传 `left_wrist` 或 `left_ee`，也不要传 RTC、history：



```Python
payload = {
    "embodiment": "franka",
    "instruction": "pick up the red block",
    "observation": {
        "images": {
            "front": jpeg_b64("front.jpg"),
            "right_wrist": jpeg_b64("right_wrist.jpg"),
        },
        "state": {
            "right_ee": {
                "position": [0.45, 0.00, 0.30],
                "rotation_rpy": [3.14, 0.00, 0.00],
                "gripper": 0.0,
            }
        },
    },
}
```



Franka 响应只包含 `actions.right_ee`，`output_source` 为 `follow`，`valid_rows` 为 `32`，按 15 Hz（约 66\.7 毫秒/帧）执行。夹爪约定是 `0.0` 表示打开、`1.0` 表示闭合。



## 5\. 入参和出参



桌面主从的 zero\-shot 只用下表里标成「要传」的字段。头、升降、底盘是 quanta\_x1\_pro 的可选字段，见表下说明。



### （1）入参

|字段|形状|说明|
|---|---|---|
|`embodiment`|字符串|`quanta_x1_pro`、`quanta_x1_pro/gripper-g`、`quanta_x1_pro/gripper-h`、`teletwin_desktop/gripper-g`、`teletwin_desktop/gripper-h`|
|`normalization`|字符串|固定 `provided`|
|`use_agent`|bool|默认不传，使用 裸VLA 模型模式|
|`instruction`|字符串|这一步要做的事|
|`observation.images.front`|JPEG|脸部相机，要传|
|`observation.images.left_wrist`|JPEG|左腕相机，要传|
|`observation.images.right_wrist`|JPEG|右腕相机，要传|
|`state.left_ee.position`|3|左臂末端 `[x, y, z]`，米，要传|
|`state.left_ee.rotation_rpy`|3|左臂 `[roll, pitch, yaw]`，弧度，要传|
|`state.left_ee.gripper`|1|左夹爪开合量，要传|
|`state.right_ee.position`|3|右臂末端 `[x, y, z]`，米，要传|
|`state.right_ee.rotation_rpy`|3|右臂 `[roll, pitch, yaw]`，弧度，要传|
|`state.right_ee.gripper`|1|右夹爪开合量，要传|



左右臂的位置和姿态都是本体坐标系里的绝对量。G 夹爪范围 \[0, 1\.526\]，H 夹爪范围 \[0, 4\.6\]。可选字段（量子 1 号 Pro）：state\.head\_pose，形状 2，\[yaw, pitch\]，弧度；state\.lift，形状 1，升降高度，米；state\.car\_pose，形状 3，底盘速度 \[vx, vy, wz\]（是速度，不是位姿）；顶层 return\_body，例如 \{"car\_pose": false, "head\_pose": false, "lift": false\}，写成 false 的部位服务端不返回动作。



### （2）出参



双臂必有的字段见下表。请求带了头、升降、底盘状态且没有被 return\_body 关掉时，actions 里还会有 head\_pose \[32, 2\]、lift \[32\]、velocity\_decomposed\_odom \[32, 3\]（底盘速度 \[vx, vy, wz\]）。底盘字段名对照：请求 state\.car\_pose 是速度；client 附带的 extra\_state\.car\_pose 是相对起点的位姿 \[x, y, yaw\]，服务端不读；响应里底盘动作叫 velocity\_decomposed\_odom；return\_body 里用 car\_pose 开关底盘。`actions` 里每一项 32 帧，下标相同是同一帧。



|字段|形状|说明|
|---|---|---|
|`embodiment`|字符串|原样回显请求里的名字|
|`actions.left_ee.position`|`[32, 3]`|左臂未来位置，米|
|`actions.left_ee.rotation_rpy`|`[32, 3]`|左臂未来姿态，弧度|
|`actions.left_ee.gripper`|`[32]`|左夹爪|
|`actions.right_ee.position`|`[32, 3]`|右臂未来位置，米|
|`actions.right_ee.rotation_rpy`|`[32, 3]`|右臂未来姿态，弧度|
|`actions.right_ee.gripper`|`[32]`|右夹爪|



## 6\. 常见错误原因

|`code`|什么时候出现|
|---|---|
|`unknown_embodiment`|名字不是 `quanta_x1_pro`、`quanta_x1_pro/gripper-g`、quanta\_x1\_pro/gripper\-h、teletwin\_desktop/gripper\-g、teletwin\_desktop/gripper\-h 之一。大写的 gripper\-G 也会失败|
|`missing_field`|空 `instruction`，缺一路相机，或缺一只手臂的 `position`、`rotation_rpy`、`gripper`|
|`image_decode_failed`|图像不是合法的 JPEG（字节或 Base64 字符串）|
|`mixed_schema`|同时写了 `embodiment` 和 `norm_key`，或同时写了 `observation` 和 `views`|
|`normalization_conflict`|`provided` 又带了 `normalizer`，或手臂状态写成了 `rotation_6d`|



# 二、Client端 WebSocket 通信协议

## 桌面主从机器：TeleTwin Desktop

#### （1）同步

同步 client 是 `DesktopClient`。PC 异步 `DesktopPCAsyncClient` 的报文与下面这份相同。

##### 发送数据格式

```JSON
{
  // 任务 async_params.embodiment，原样放进请求
  "embodiment": "teletwin_desktop/gripper-g",
  // 只有配置了才出现。client 只允许 "provided"（别名 "catalog" 会先改成 provided）
  "normalization": "provided",
  // 任务 instruction，已从字符串数组收成一个字符串
  "instruction": "pick up the cup",
  "observation": {
    "images": {
      "front": "<JPEG bytes>",       // 内部 camera_front，脸部相机
      "left_wrist": "<JPEG bytes>",  // 内部 camera_left
      "right_wrist": "<JPEG bytes>"  // 内部 camera_right。某一路是 null 时该键不出现
    },
    "state": {
      // 由 follow1_pos 的 7 个数拆出。位置米，旋转弧度
      // rotation_rpy = [roll, pitch, yaw]，旋转矩阵 Rz(yaw)·Ry(pitch)·Rx(roll)
      "left_ee": {
        "position": [0.42, 0.18, 0.31],
        "rotation_rpy": [0.01, 1.55, 0.02],
        "gripper": 0.04
      },
      "right_ee": {
        "position": [0.41, -0.19, 0.30],
        "rotation_rpy": [-0.02, 1.57, 0.01],
        "gripper": 0.03
      }
    },
    // 没有映射进 state 的内部字段。服务端当前推理不读这里
    "extra_state": {
      // 六轴臂：6 个关节 + 末尾夹爪，共 7 维。七轴臂是 8 维
      "follow1_joints": [0.1, -0.4, 0.2, 1.2, 0.0, 0.3],   // 去掉末尾夹爪，(N,)
      "follow2_joints": [0.1, 0.4, 0.2, 1.2, 0.0, 0.3],
      "follow1_joints_cur": [0.2, 0.1, 0.0, 0.4, 0.0, 0.1, 0.05],  // 关节力矩 + 夹爪力矩
      "follow2_joints_cur": [0.2, 0.1, 0.0, 0.4, 0.0, 0.1, 0.04],
      "follow1_joints_dev": [0.0, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0],     // (N,) 只有手臂速度，末位是夹爪占位 0
      "follow2_joints_dev": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      "follow1_end_effort_force": [0.1, -0.2, 1.4],    // 末端力，local，(3,)
      "follow1_end_effort_torque": [0.0, 0.01, 0.0],   // 末端力矩，local，(3,)
      "follow2_end_effort_force": [0.0, 0.1, 1.2],
      "follow2_end_effort_torque": [0.0, 0.0, 0.0]
    }
  }
}
```



##### 接收数据格式

Desktop 的状态里没有头、升降、底盘，响应里也就没有这三项。

```JSON
{
  "embodiment": "teletwin_desktop/gripper-g",   // 原样回显请求
  "actions": {
    "left_ee": {
      "position": [                      // 实际形状 [32, 3]，这里只写前 2 帧
        [0.421, 0.181, 0.309],
        [0.422, 0.182, 0.308]
      ],
      "rotation_rpy": [                  // 实际形状 [32, 3]，[roll, pitch, yaw]
        [0.011, 1.549, 0.021],
        [0.012, 1.548, 0.022]
      ],
      "gripper": [0.041, 0.042]          // 实际形状 [32]
    },
    "right_ee": {
      "position": [
        [0.411, -0.191, 0.301],
        [0.412, -0.190, 0.302]
      ],
      "rotation_rpy": [
        [-0.019, 1.569, 0.011],
        [-0.018, 1.568, 0.012]
      ],
      "gripper": [0.031, 0.032]
    }
  }
}
```

同一下标是同一帧。`actions.left_ee.gripper[5]` 和 `actions.left_ee.position[5]` 一起执行。

#### （2）RTC

RTC client 是 `DesktopRTCAsyncClient`。下面是已经有上一拍动作时的一帧。第一拍没有 `use_rtc` 这一组，其余与同步相同。follow1\_joints 在 RTC 里保留末尾夹爪（Desktop 同步版和 EX001 都不带夹爪，这是 client 实现差异）。

##### 发送数据格式

```JSON
{
  "embodiment": "teletwin_desktop/gripper-g",
  "normalization": "provided",
  "instruction": "pick up the cup",
  "observation": {
    "images": {
      "front": "<JPEG bytes>",
      "left_wrist": "<JPEG bytes>",
      "right_wrist": "<JPEG bytes>"
    },
    "state": {
      "left_ee": {
        "position": [0.42, 0.18, 0.31],
        "rotation_rpy": [0.01, 1.55, 0.02],
        "gripper": 0.04
      },
      "right_ee": {
        "position": [0.41, -0.19, 0.30],
        "rotation_rpy": [-0.02, 1.57, 0.01],
        "gripper": 0.03
      }
    },
    "extra_state": {
      // RTC 保留末尾夹爪，比同步多 1 维
      "follow1_joints": [0.1, -0.4, 0.2, 1.2, 0.0, 0.3, 0.04],
      "follow2_joints": [0.1, 0.4, 0.2, 1.2, 0.0, 0.3, 0.03],
      "follow1_joints_cur": [0.2, 0.1, 0.0, 0.4, 0.0, 0.1, 0.05],
      "follow2_joints_cur": [0.2, 0.1, 0.0, 0.4, 0.0, 0.1, 0.04],
      "follow1_joints_dev": [0.0, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0],
      "follow2_joints_dev": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      "follow1_end_effort_force": [0.1, -0.2, 1.4],
      "follow1_end_effort_torque": [0.0, 0.01, 0.0],
      "follow2_end_effort_force": [0.0, 0.1, 1.2],
      "follow2_end_effort_torque": [0.0, 0.0, 0.0]
    }
  },
  // 仅上一拍还有可用前缀时出现。服务端 inference_delay 只接受 1、2、3、4
  "rtc_mode": "training_time",
  "use_rtc": true,
  "inference_delay": 4,
  "num_flow_steps": 10,
  "prev_action_chunk": {
    "left_ee": {
      "position": [[0.420, 0.180, 0.310], [0.421, 0.181, 0.309]],
      "rotation_rpy": [[0.010, 1.550, 0.020], [0.011, 1.549, 0.021]],
      "gripper": [0.040, 0.041]
    },
    "right_ee": {
      "position": [[0.410, -0.190, 0.300], [0.411, -0.191, 0.301]],
      "rotation_rpy": [[-0.020, 1.570, 0.010], [-0.019, 1.569, 0.011]],
      "gripper": [0.030, 0.031]
    }
  }
}
```



##### 接收数据格式

```JSON
{
  "embodiment": "teletwin_desktop/gripper-g",
  "actions": {
    "left_ee": {
      "position": [[0.421, 0.181, 0.309], [0.422, 0.182, 0.308]],
      "rotation_rpy": [[0.011, 1.549, 0.021], [0.012, 1.548, 0.022]],
      "gripper": [0.041, 0.042]
    },
    "right_ee": {
      "position": [[0.411, -0.191, 0.301], [0.412, -0.190, 0.302]],
      "rotation_rpy": [[-0.019, 1.569, 0.011], [-0.018, 1.568, 0.012]],
      "gripper": [0.031, 0.032]
    }
  }
  // "rtc": {"enabled": true, "effective_delay": 4, "trained_max_delay": 4}
}
```

`inference_delay` 大于 4 时，服务端回 `rtc_delay_exceeds_training`，没有 `actions`。

## 量子1号 Pro：Quanta\_X1\_Pro（x86）

状态里写了头、升降、底盘速度，服务端按轮式 `quanta_x1_pro` 推理。`observation.state.car_pose` 是速度 `[vx, vy, wz]`，不是位姿。

#### （1）同步

同步 client 是 `EX001Client`。PC 异步 `EX001PCAsyncClient` 的公开字段与下面相同。

##### 发送数据格式

```JSON
{
  "embodiment": "quanta_x1_pro/gripper-g",
  "normalization": "provided",
  "instruction": "fold the towel",
  "observation": {
    "images": {
      "front": "<JPEG bytes>",
      "left_wrist": "<JPEG bytes>",
      "right_wrist": "<JPEG bytes>"
    },
    "state": {
      "left_ee": {
        "position": [0.35, 0.20, 0.90],
        "rotation_rpy": [0.02, 1.20, -0.01],
        "gripper": 0.02
      },
      "right_ee": {
        "position": [0.36, -0.21, 0.91],
        "rotation_rpy": [0.01, 1.22, 0.00],
        "gripper": 0.02
      },
      "head_pose": [0.10, -0.20],   // [yaw, pitch]，弧度
      "lift": 0.45,                 // 升降高度，米
      "car_pose": [0.05, 0.00, 0.01] // 速度 [vx, vy, wz]。第一帧是 [0, 0, 0]
    },
    "extra_state": {
      "follow1_joints": [0.2, -0.5, 0.1, 1.4, 0.0, 0.2],   // 纯手臂，不含夹爪
      "follow2_joints": [0.2, 0.5, 0.1, 1.4, 0.0, 0.2],
      "follow1_joints_cur": [0.1, 0.0, 0.2, 0.3, 0.0, 0.1, 0.01],
      "follow2_joints_cur": [0.1, 0.0, 0.2, 0.3, 0.0, 0.1, 0.01],
      "follow1_joints_dev": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  // 末位夹爪占位 0
      "follow2_joints_dev": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      // 这是相对起点的位姿 [x, y, yaw]，和上面的速度 car_pose 不是同一个量
      "car_pose": [0.12, -0.03, 0.08]
    }
  }
}
```



##### 接收数据格式

```JSON
{
  "embodiment": "quanta_x1_pro/gripper-g",
  "actions": {
    "left_ee": {
      "position": [[0.351, 0.201, 0.901], [0.352, 0.202, 0.900]],
      "rotation_rpy": [[0.021, 1.201, -0.009], [0.022, 1.200, -0.008]],
      "gripper": [0.021, 0.022]
    },
    "right_ee": {
      "position": [[0.361, -0.211, 0.911], [0.362, -0.210, 0.910]],
      "rotation_rpy": [[0.011, 1.221, 0.001], [0.012, 1.220, 0.002]],
      "gripper": [0.021, 0.022]
    },
    "head_pose": [[0.10, -0.20], [0.11, -0.19]],                 // 实际 [32, 2]
    "lift": [0.45, 0.451],                                       // 实际 [32]
    "velocity_decomposed_odom": [[0.05, 0.00, 0.01], [0.05, 0.00, 0.02]]  // 实际 [32, 3]，速度
  }
}
```



#### （2）RTC

RTC client 是 `EX001AsyncClient`。第一拍没有 `use_rtc`。`prev_action_chunk` 只有左右臂。

##### 发送数据格式

```JSON
{
  "embodiment": "quanta_x1_pro/gripper-g",
  "normalization": "provided",
  "instruction": "fold the towel",
  "observation": {
    "images": {
      "front": "<JPEG bytes>",
      "left_wrist": "<JPEG bytes>",
      "right_wrist": "<JPEG bytes>"
    },
    "state": {
      "left_ee": {
        "position": [0.35, 0.20, 0.90],
        "rotation_rpy": [0.02, 1.20, -0.01],
        "gripper": 0.02
      },
      "right_ee": {
        "position": [0.36, -0.21, 0.91],
        "rotation_rpy": [0.01, 1.22, 0.00],
        "gripper": 0.02
      },
      "head_pose": [0.10, -0.20],
      "lift": 0.45,
      "car_pose": [0.05, 0.00, 0.01]
    },
    "extra_state": {
      "follow1_joints": [0.2, -0.5, 0.1, 1.4, 0.0, 0.2],
      "follow2_joints": [0.2, 0.5, 0.1, 1.4, 0.0, 0.2],
      "follow1_joints_cur": [0.1, 0.0, 0.2, 0.3, 0.0, 0.1, 0.01],
      "follow2_joints_cur": [0.1, 0.0, 0.2, 0.3, 0.0, 0.1, 0.01],
      "follow1_joints_dev": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      "follow2_joints_dev": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      "car_pose": [0.12, -0.03, 0.08]
    }
  },
  "rtc_mode": "training_time",
  "use_rtc": true,
  "inference_delay": 4,
  "num_flow_steps": 10,
  "prev_action_chunk": {
    "left_ee": {
      "position": [[0.350, 0.200, 0.900], [0.351, 0.201, 0.901]],
      "rotation_rpy": [[0.020, 1.200, -0.010], [0.021, 1.201, -0.009]],
      "gripper": [0.020, 0.021]
    },
    "right_ee": {
      "position": [[0.360, -0.210, 0.910], [0.361, -0.211, 0.911]],
      "rotation_rpy": [[0.010, 1.220, 0.000], [0.011, 1.221, 0.001]],
      "gripper": [0.020, 0.021]
    }
  }
}
```



##### 接收数据格式

```JSON
{
  "embodiment": "quanta_x1_pro/gripper-g",
  "actions": {
    "left_ee": {
      "position": [[0.351, 0.201, 0.901], [0.352, 0.202, 0.900]],
      "rotation_rpy": [[0.021, 1.201, -0.009], [0.022, 1.200, -0.008]],
      "gripper": [0.021, 0.022]
    },
    "right_ee": {
      "position": [[0.361, -0.211, 0.911], [0.362, -0.210, 0.910]],
      "rotation_rpy": [[0.011, 1.221, 0.001], [0.012, 1.220, 0.002]],
      "gripper": [0.021, 0.022]
    },
    "head_pose": [[0.10, -0.20], [0.11, -0.19]],
    "lift": [0.45, 0.451],
    "velocity_decomposed_odom": [[0.05, 0.00, 0.01], [0.05, 0.00, 0.02]]
  }
  // "rtc": {"enabled": true, "effective_delay": 4, "trained_max_delay": 4}
}
```



## 量子1号 Pro：Quanta\_X1\_Pro（Orin）

三路图来自共享内存 NV12，公开键名仍是 `front`、`left_wrist`、`right_wrist`，内容是 JPEG 字节（image\_wire\_format=base64 时为 Base64 字符串）。

#### （1）同步

同步、PC 异步的字段和 EX001 x86 同步相同。图像来自 `xrcam_head_left_eye`、`xrcam_left_wrist`、`xrcam_right_wrist`。

##### 发送数据格式

```JSON
{
  "embodiment": "quanta_x1_pro/gripper-g",
  "normalization": "provided",
  "instruction": "fold the towel",
  "observation": {
    "images": {
      "front": "<JPEG bytes>",       // xrcam_head_left_eye
      "left_wrist": "<JPEG bytes>",  // xrcam_left_wrist
      "right_wrist": "<JPEG bytes>"  // xrcam_right_wrist
    },
    "state": {
      "left_ee": {
        "position": [0.35, 0.20, 0.90],
        "rotation_rpy": [0.02, 1.20, -0.01],
        "gripper": 0.02
      },
      "right_ee": {
        "position": [0.36, -0.21, 0.91],
        "rotation_rpy": [0.01, 1.22, 0.00],
        "gripper": 0.02
      },
      "head_pose": [0.10, -0.20],
      "lift": 0.45,
      "car_pose": [0.05, 0.00, 0.01]
    },
    "extra_state": {
      "follow1_joints": [0.2, -0.5, 0.1, 1.4, 0.0, 0.2],
      "follow2_joints": [0.2, 0.5, 0.1, 1.4, 0.0, 0.2],
      "follow1_joints_cur": [0.1, 0.0, 0.2, 0.3, 0.0, 0.1, 0.01],
      "follow2_joints_cur": [0.1, 0.0, 0.2, 0.3, 0.0, 0.1, 0.01],
      "follow1_joints_dev": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      "follow2_joints_dev": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      "car_pose": [0.12, -0.03, 0.08]
    }
  }
}
```



##### 接收数据格式

```JSON
{
  "embodiment": "quanta_x1_pro/gripper-g",
  "actions": {
    "left_ee": {
      "position": [[0.351, 0.201, 0.901], [0.352, 0.202, 0.900]],
      "rotation_rpy": [[0.021, 1.201, -0.009], [0.022, 1.200, -0.008]],
      "gripper": [0.021, 0.022]
    },
    "right_ee": {
      "position": [[0.361, -0.211, 0.911], [0.362, -0.210, 0.910]],
      "rotation_rpy": [[0.011, 1.221, 0.001], [0.012, 1.220, 0.002]],
      "gripper": [0.021, 0.022]
    },
    "head_pose": [[0.10, -0.20], [0.11, -0.19]],
    "lift": [0.45, 0.451],
    "velocity_decomposed_odom": [[0.05, 0.00, 0.01], [0.05, 0.00, 0.02]]
  }
}
```



#### （2）RTC

Orin RTC 使用 `EX001OrinClientRTC`。比 x86 RTC 多 `image_encoding` 和 `image_pipeline`。observation\.images 是 JPEG 字节。

##### 发送数据格式

```JSON
{
  "embodiment": "quanta_x1_pro/gripper-g",
  "normalization": "provided",
  "instruction": "fold the towel",
  "observation": {
    "images": {
      "front": "<JPEG bytes>",
      "left_wrist": "<JPEG bytes>",
      "right_wrist": "<JPEG bytes>"
    },
    "state": {
      "left_ee": {
        "position": [0.35, 0.20, 0.90],
        "rotation_rpy": [0.02, 1.20, -0.01],
        "gripper": 0.02
      },
      "right_ee": {
        "position": [0.36, -0.21, 0.91],
        "rotation_rpy": [0.01, 1.22, 0.00],
        "gripper": 0.02
      },
      "head_pose": [0.10, -0.20],
      "lift": 0.45,
      "car_pose": [0.05, 0.00, 0.01]
    },
    "extra_state": {
      "follow1_joints": [0.2, -0.5, 0.1, 1.4, 0.0, 0.2],
      "follow2_joints": [0.2, 0.5, 0.1, 1.4, 0.0, 0.2],
      "follow1_joints_cur": [0.1, 0.0, 0.2, 0.3, 0.0, 0.1, 0.01],
      "follow2_joints_cur": [0.1, 0.0, 0.2, 0.3, 0.0, 0.1, 0.01],
      "follow1_joints_dev": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      "follow2_joints_dev": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      "car_pose": [0.12, -0.03, 0.08]
    }
  },
  "image_encoding": "jpeg",
  "image_pipeline": {
    "resize": "cuda",
    "encode": "jpeg",
    "wire": "raw"   // 默认 image_wire_format=jpeg，images 是 JPEG 字节；image_wire_format=base64 时这里是 "base64"
  },
  "rtc_mode": "training_time",
  "use_rtc": true,
  "inference_delay": 4,
  "num_flow_steps": 10,
  "prev_action_chunk": {
    "left_ee": {
      "position": [[0.350, 0.200, 0.900], [0.351, 0.201, 0.901]],
      "rotation_rpy": [[0.020, 1.200, -0.010], [0.021, 1.201, -0.009]],
      "gripper": [0.020, 0.021]
    },
    "right_ee": {
      "position": [[0.360, -0.210, 0.910], [0.361, -0.211, 0.911]],
      "rotation_rpy": [[0.010, 1.220, 0.000], [0.011, 1.221, 0.001]],
      "gripper": [0.020, 0.021]
    }
  }
}
```



##### 接收数据格式

回包和 EX001 x86 RTC 相同。`image_encoding` 只出现在请求里。

```JSON
{
  "embodiment": "quanta_x1_pro/gripper-g",
  "actions": {
    "left_ee": {
      "position": [[0.351, 0.201, 0.901], [0.352, 0.202, 0.900]],
      "rotation_rpy": [[0.021, 1.201, -0.009], [0.022, 1.200, -0.008]],
      "gripper": [0.021, 0.022]
    },
    "right_ee": {
      "position": [[0.361, -0.211, 0.911], [0.362, -0.210, 0.910]],
      "rotation_rpy": [[0.011, 1.221, 0.001], [0.012, 1.220, 0.002]],
      "gripper": [0.021, 0.022]
    },
    "head_pose": [[0.10, -0.20], [0.11, -0.19]],
    "lift": [0.45, 0.451],
    "velocity_decomposed_odom": [[0.05, 0.00, 0.01], [0.05, 0.00, 0.02]]
  }
  // "rtc": {"enabled": true, "effective_delay": 4, "trained_max_delay": 4}
}
```

---



# 三、Client端启动推理配置参数

这些字段交给推理任务，用来选 client、连服务、决定插值。它们本身不是每一拍的观测。会写进 WebSocket 请求的只有：instruction、embodiment、normalization、return\_body、use\_history、session\_id，以及 RTC 运行时算出来的 `use_rtc` / `inference_delay` / `num_flow_steps` 等。

`model_name`、`check_point` 只做记录，不进请求，也不决定连哪台服务。权重在 `model_address` 那个进程里。

### 推理参数

#### （1）任务级字段

#### `（2）infer_params`：时序

不写时使用默认值（下表默认值按 public\_v2，命令里带 \-\-embodiment 时自动启用）。也可以写成驼峰 `inferParams`。整段如果是字符串，client 会先 `json.loads`。

#### `（3）async_params`：协议和链路

`algorithm` 的取值：

### 具体示例

三份都是 `public_v2`。夹爪后缀按实机改成 `gripper-g` 或 `gripper-h`。

#### （1）示例 1：TeleTwin Desktop 同步模式

对应第一节 1\.（1）的发送和接收。`observation.state` 只有左右臂。

```JSON
{
  "model_address": "wss://maas-api.x2robot.com/v1/vla/wallx",
  "model_name": "desktop_pick",
  "robot_type": "desktop",
  "robot_mode": "end_pose",
  "instruction": "pick up the cup",
  "infer_type": "sync",
  "infer_params": {
    "action_horizon": 32,
    "control_dt": 0.005,
    "interpolate_multiplier": 7,
    "async_params": {
      "api_schema": "public_v2",
      "api_key": "<API_KEY>",
      "embodiment": "teletwin_desktop/gripper-g",
      "normalization": "provided",
      "algorithm": "sync"
    }
  }
}
```



#### （2）示例 2：Quanta\_X1\_Pro（x86）RTC模式

对应第一节 2\.（2）。`max_inference_delay` 写成 `4`，与服务端 `trained_max_delay` 对齐。稳态帧会带 `use_rtc` 和 `prev_action_chunk`。

```JSON
{
  "model_address": "wss://maas-api.x2robot.com/v1/vla/wallx",
  "model_name": "ex001_fold",
  "robot_type": "ex001",
  "robot_mode": "end_pose",
  "instruction": "fold the towel",
  "infer_type": "async",
  "infer_params": {
    "action_horizon": 32,
    "control_dt": 0.005,
    "interpolate_multiplier": 8,
    "async_params": {
      "api_schema": "public_v2",
      "api_key": "<API_KEY>",
      "embodiment": "quanta_x1_pro/gripper-g",
      "normalization": "provided",
      "algorithm": "training_time_rtc",
      "execute_horizon": 6,
      "delay_queue_size": 10,
      "initial_delay_estimate": 4,
      "max_inference_delay": 4,
      "num_flow_steps": 10,
      "rtc_cap_enable": false
    }
  }
}
```



#### （3）示例 3：Quanta\_X1\_Pro（Orin）RTC模式

报文对应第一节 3\.（2）。机器是 Orin 时，同一份 `robot_type: "ex001"` 会选 `EX001OrinClientRTC`。这里额外关掉响应里的头、升降、底盘，并写上 Orin 相机参数。请求的 `observation.state` 里这三项仍然在。

```JSON
{
  "model_address": "wss://maas-api.x2robot.com/v1/vla/wallx",
  "model_name": "ex001_orin_fold",
  "robot_type": "ex001",
  "robot_mode": "end_pose",
  "instruction": "fold the towel",
  "infer_type": "async",
  "infer_params": {
    "action_horizon": 32,
    "control_dt": 0.005,
    "interpolate_multiplier": 8,
    "async_params": {
      "api_schema": "public_v2",
      "api_key": "<API_KEY>",
      "embodiment": "quanta_x1_pro/gripper-g",
      "normalization": "provided",
      "algorithm": "training_time_rtc",
      "execute_horizon": 6,
      "delay_queue_size": 10,
      "initial_delay_estimate": 4,
      "max_inference_delay": 4,
      "num_flow_steps": 10,
      "camera_resize_width": 480,
      "camera_jpeg_quality": 85,
      "camera_max_skew_ms": 30,
      "camera_snapshot_timeout_s": 0.2,
      "return_body": {
        "car_pose": false,
        "head_pose": false,
        "lift": false
      }
    }
  }
}
```

# 四、在Client 启动推理

## 修改 client 版本（两种机型通用）

desktop与ex001机型相同，desktop/ex001\_client（desktop/ex001\-client\_robot\_client\-1）

当前 API 推理、bus2610 对应客户端最新版本为：**v00\.13\.15**，需要确保 client 为这个版本才可以

修改方法：

1. 可以打开浏览器（推荐使用最新版 Chrome），输入机器 IP:9000 进入容器（只输入 IP 则进入Webui）

用户名：admin，密码：xsquarerobot

2. 单击 local 进入portainer 内：

![image\.png](图片和附件/image%205.png)

3. 点击左侧 stack 找到 desktop\_client/ex001\_client ，单击进入

![image\.png](图片和附件/image%204.png)

![image\.png](图片和附件/image%206.png)

也有第二种搜索方法，直接去找容器

![image\.png](图片和附件/image%203.png)

是 v00\.13\.11 或更高版本即可继续（Orin 机器不要用 v00\.13\.09 / v00\.13\.10，这两个 arm64 镜像的相机不可用）

推理参数见本文第三章「Client端启动推理配置参数」：[Wallx API \+ 推理教程](https://x2-robot.feishu.cn/wiki/Ah9Cwso78i063fkmZh9cTNjynen?create_from=create_doc_to_wiki#share-Rf1pd0lKHoQ4GXxqiSpclnfTnUg)

## TeleTwin Desktop 推理

### 进入容器

这里有两种进入容器的方法：

1. 网页进入终端，照前文找到 client 容器

![image\.png](图片和附件/image.png)

![image\.png](图片和附件/image%208.png)

connect即可进入终端

2. 自己的电脑 ssh 连接机器进入容器

ssh xr@ip，密码请咨询相关人士获取（没有密码也没关系，网页进入容器也是一模一样的）

![image\.png](图片和附件/image%207.png)

通过 如下命令 进入容器

```Bash
docker exec -it desktop_client-robot_client-1 bash
```

注意，某些机器容器名称可能为 desktop\-robot\_client\-1，需要到网页上确认容器名称

### 脚本发起推理

当前 desktop 机型使用的脚本为：

```Plain Text
/opt/xr/bot/x2robot_client/share/x2robot_client/scripts/start_desktop.sh
```

![image\.png](图片和附件/image%202.png)

紧接着即可发起推理，以下为示例

#### 同步模式

```Bash
bash /opt/xr/bot/x2robot_client/share/x2robot_client/scripts/start_desktop.sh \
  --attach \
  --model-address **Address（需要替换）** \
  --infer-type sync \
  --instruction "put the spoon into the bowl" \
  --embodiment teletwin_desktop/gripper-g \
  --infer-params '{"action_horizon":32,"control_dt":0.005,"interpolate_multiplier":7,"async_params":{"algorithm":"sync","api_key":"**<API_KEY>**"}}' \
  --home-on-stop
```

Ctrl \+ C 停止之后，机器会自动回零（这是因为加了“\-\-home\-on\-stop”）

这里如果多摁了 Ctrl \+ C 或者其他情况机器未回零，可以参考附录回零命令



如果使用 agent 功能，则使用如下请求：

```JSON
bash /opt/xr/bot/x2robot_client/share/x2robot_client/scripts/start_desktop.sh \
  --attach \
  --model-address **Address（需要替换）** \
  --infer-type sync \
  --instruction "put the spoon into the bowl" \
  --embodiment teletwin_desktop/gripper-g \
  --infer-params '{"action_horizon":32,"control_dt":0.005,"interpolate_multiplier":7,"async_params":{"use_agent":true,"algorithm":"sync","api_key":"**<API_KEY>**"}}' \
  --home-on-stop
```





#### RTC 推理模式

```Bash
bash /opt/xr/bot/x2robot_client/share/x2robot_client/scripts/start_desktop.sh \
  --attach \
  --model-address **Address（需要替换）** \
  --infer-type async \
  --instruction "put the spoon into the bowl" \
  --embodiment teletwin_desktop/gripper-g \
  --camera-resize-width 448 \
  --infer-params '{"action_horizon":32,"control_dt":0.005,"interpolate_multiplier":8,"async_params":{"algorithm":"training_time_rtc","api_key":"**<API_KEY>**"}}' \
  --home-on-stop
```

### 分析推理

这里提供一种方式为：容器的日志协助Debug

依旧是容器内，单击即可

![image\.png](图片和附件/image%201.png)

![image\.png](图片和附件/image%209.png)

### Desktop 常用命令

1. 机械臂控制器使能（一般用不到）

```Bash
source /opt/xr/bot/setup.bash

ros2 service call /realtime_controller_manager/hardware_enabled \
  protocol/srv/HardwareEnabled "{enabled: true}"
```

2. Desktop 手动回零（mode 11 → 1）

```Bash
source /opt/xr/bot/setup.bash

ros2 service call /realtime_controller_manager/switch_controller_mode \
  protocol/srv/SwitchControllerMode "{mode: 11}"

ros2 service call /realtime_controller_manager/switch_controller_mode \
  protocol/srv/SwitchControllerMode "{mode: 1}"
```

## Quanta\_X1\_Pro  推理

![image\.png](图片和附件/image%2010.png)

这里脚本对应的机器型号是：**quanta\_x1\_pro/gripper\-g（EX001 G夹爪）**

### 脚本推理

#### 同步

```Bash
bash /opt/xr/bot/x2robot_client/share/x2robot_client/scripts/start_ex001.sh \
  --attach \
  --model-address **Address（需要替换）** \
  --infer-type sync \
  --instruction "put the spoon into the bowl" \
  --embodiment quanta_x1_pro/gripper-g \
  --infer-params '{"action_horizon":32,"control_dt":0.005,"interpolate_multiplier":7,"async_params":{"algorithm":"sync","api_key":"**<API_KEY>**"}}' \
  --home-on-stop
```

#### Training time RTC 推理模式

```Bash
bash /opt/xr/bot/x2robot_client/share/x2robot_client/scripts/start_ex001.sh \
  --attach \
  --model-address **Address（需要替换）** \
  --infer-type async \
  --instruction "put the spoon into the bowl" \
  --embodiment quanta_x1_pro/gripper-g \
  --camera-resize-width 448 \
  --infer-params '{"action_horizon":32,"control_dt":0.005,"interpolate_multiplier":8,"async_params":{"algorithm":"training_time_rtc","api_key":"**<API_KEY>**"}}' \
  --home-on-stop
```

#### 参数含义

**两套都有的参数（命令里带 \-\-embodiment 时自动启用 public\_v2，并补齐 api\_schema、image\_wire\_format=jpeg、use\_history=true 和 RTC 默认值，不需要手写）**

**只在异步里有的参数**

**异步里没写、但会用默认值的参数**

- `hil_max_interpolate_multiplier`：默认 16，是 M 的上限。

- `fallback_to_sync_on_max_interpolate`：默认 true，即 M 到上限后允许降级为同步。

- `sync_fallback_horizon`：默认 16，即降级为同步后每段只执行 16 步。

- `auto_jpeg_quality_by_latency`：没写 `camera_jpeg_quality` 时默认开启。网络快时用 JPEG 质量 85，慢时用 75。

- `interpolation_mode`：默认 linear。只有 linear 模式下自适应 RTC 才会生效。

**同步模式的行为**
每次请求一段 32 步动作，执行完之后再请求下一段，中间会停顿一个推理耗时。没有 RTC 的重叠衔接，也没有自适应调速。

### 只动双臂的脚本推理（带 `return_body`）

**同步**

```Bash
bash /opt/xr/bot/x2robot_client/share/x2robot_client/scripts/start_ex001.sh \
  --attach \
  --model-address **Address（需要替换）** \
  --infer-type sync \
  --instruction "put the spoon into the bowl" \
  --embodiment quanta_x1_pro/gripper-g \
  --return-body '{"car_pose":false,"head_pose":false,"lift":false}' \
  --infer-params '{"action_horizon":32,"control_dt":0.005,"interpolate_multiplier":7,"async_params":{"algorithm":"sync","api_key":"**<API_KEY>**"}}' \
  --home-on-stop
```

**Training time rtc**

```Bash
bash /opt/xr/bot/x2robot_client/share/x2robot_client/scripts/start_ex001.sh \
  --attach \
  --model-address **Address（需要替换）** \
  --infer-type async \
  --instruction "put the spoon into the bowl" \
  --embodiment quanta_x1_pro/gripper-g \
  --camera-resize-width 448 \
  --return-body '{"car_pose":false,"head_pose":false,"lift":false}' \
  --infer-params '{"action_horizon":32,"control_dt":0.005,"interpolate_multiplier":8,"async_params":{"algorithm":"training_time_rtc","api_key":"**<API_KEY>**"}}' \
  --home-on-stop
```

`return_body` 的意思是让服务端不返回底盘（`car_pose`）、头部（`head_pose`）和升降（`lift`）的动作。服务端不返回，client 就不会驱动这三部分，它们保持推理开始时的位置。这样只有双臂和夹爪在动。

### 附录一：Quanta\_X1\_Pro 常用命令

1. 硬件使能（一般用不到）

```Bash
source /opt/xr/bot/setup.bash

ros2 service call /realtime_controller_manager/hardware_enabled \
  protocol/srv/HardwareEnabled "{enabled: true}"
```

2. Quanta\_X1\_Pro 仅双臂回零（mode 9 → 1）

```Bash
source /opt/xr/bot/setup.bash

ros2 service call /realtime_controller_manager/switch_controller_mode \
  protocol/srv/SwitchControllerMode "{mode: 9}"

ros2 service call /realtime_controller_manager/switch_controller_mode \
  protocol/srv/SwitchControllerMode "{mode: 1}"
```

3. 调整升降腰高度

```Bash
source /opt/xr/bot/setup.bash

# 使能绝对位置控制器
ros2 control switch_controllers \
  --deactivate lift_relative_movej_controller lift_joint_trajectory_controller \
  --activate lift_absolute_movej_controller \
  --best-effort

# 再发送目标位置（这里示例 0.40m ）
ros2 topic pub --once /lift_position_controller/commands \
  std_msgs/msg/Float64MultiArray "{data: [0.40]}"
```

查看当前升降腰高度

```Bash
source /opt/xr/bot/setup.bash

ros2 topic echo --once /lift/joint_states
```

4. 头部回零（建议不要动头部）

```Bash
source /opt/xr/bot/setup.bash

ros2 service call /hal/head/pan_tilt_control \
  protocol/srv/HeadPanTiltControl \
  "{yaw_position: 0.0, yaw_velocity: 0.24, pitch_position: 0.24, pitch_velocity: 0.24}"
```

### 附录二：更新client版本

单独更新client的步骤如下：

![image](图片和附件/image%201.jpeg)



把下面的版本替换成 v00\.13\.11以上

![image](图片和附件/image%202.jpeg)





然后更新一下启动命令

启动命令如下：

```JSON
'bash' '-i' '-c' 'source /opt/xr/bot/setup.bash && ros2 launch x2robot_infer infer_with_dispatcher.launch.py'
```



![image](图片和附件/image.jpeg)



配置好后



点击

Deploy the container





# 五、使用示例

本节用“把勺子放进碗里”串联前四节的接口与配置：第二节的 client 发送实时观测，第一节的 API 返回双臂动作，client 再按第三、四节的参数执行，并采集下一轮观测。示例使用 Desktop、G 夹爪和同步推理。

client 负责观测采集与动作执行，API 负责动作预测；下面用一个 harness 中间层演示如何读取、处理和转发这两类接口的数据。

## 搭建 harness 系统

本例的连接关系为“机器人 client ↔ harness ↔ WALLX API”。client 的 model\_address 指向 harness；harness 使用第一节的 API 地址和 key 连接模型服务。两侧消息均沿用前文的二进制 MessagePack 协议。

下面采用与第一节一致的同步 WebSocket 接口，按“接收观测—请求动作—返回 client”的顺序运行。将本节公共代码、六个函数和末尾的串联代码按顺序保存为同一个 harness\_example\.py 文件。使用 Python 3\.10 或更新版本，安装依赖：

```Bash
python3 -m pip install "websockets>=15,<18" "msgpack>=1,<2" "msgpack-numpy>=0.4.8,<0.5" "numpy>=1.26,<3"
```

公共代码用于读取连接信息，并对 client 观测和 API 动作做 MessagePack / NumPy 编解码：

```Python
import copy
import os

import msgpack
import msgpack_numpy
import numpy as np
from websockets.sync.client import connect
from websockets.sync.server import serve
from websockets.exceptions import ConnectionClosed

API_URL = os.environ.get("WALLX_ENDPOINT", "wss://maas-api.x2robot.com/v1/vla/wallx")
API_KEY = os.environ.get("WALLX_API_KEY", "")
TIMEOUT = 60
MAX_SIZE = 64 * 1024 * 1024


def unpack(frame):
    if not isinstance(frame, bytes):
        raise ValueError("expected binary MessagePack frame")
    return msgpack.unpackb(frame, raw=False, object_hook=msgpack_numpy.decode)


def pack(value):
    return msgpack.packb(value, use_bin_type=True, default=msgpack_numpy.encode)
```

## 从机器端 client 获取 obs

对应第二节的 client 发送格式。client 连接后，把当前三路相机和双臂状态发来；本步骤解码并保留完整请求。图像位于 observation\.images，左右臂的 position、rotation\_rpy、gripper 位于 observation\.state。

```Python
def receive_observation(client_ws):
    request = unpack(client_ws.recv())
    if not isinstance(request, dict):
        raise ValueError("request must be an object")
    # observation.images 含 front、left_wrist、right_wrist 三路图像。
    # observation.state 含 left_ee、right_ee 两臂的当前状态。
    return request  # 保留完整请求，供下一步使用。
```

这里读取的是 client 已采集的实时观测。下一步继续使用同一份请求中的本体、任务指令和观测字段。

## 对obs 进行处理

对应第一节的 API 入参要求。本例沿用 client 的“put the spoon into the bowl”指令，检查非空字符串及 normalization=provided，并保留当前观测。需要分阶段执行任务时，可在这一步将 instruction 改成当前子目标。

```Python
def process_observation(request):
    payload = copy.deepcopy(request)
    if any(k in payload for k in ("use_rtc", "prev_action_chunk", "inference_delay")):
        raise ValueError("this example uses sync inference without RTC")
    if payload.get("normalization") != "provided":
        raise ValueError("normalization must be provided")
    instruction = payload.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction must be a non-empty string")
    payload["instruction"] = instruction.strip()
    # 如需选择子目标，可在这里更新 instruction；本例沿用 client 的任务指令。
    # observation 的实时图像、绝对位置、RPY 和夹爪数值均保留。
    return payload
```

处理后仍是完整 payload：embodiment \+ normalization \+ instruction \+ observation。位置和姿态保持前文规定的绝对量、米和弧度。

## 往 API 发送 obs

对应第一节的 WebSocket 调用方式。完成 API 连接并先读取 metadata 后，将上一步的完整 payload 编码为二进制 MessagePack 发送；三路图像原样转发 client 提供的 JPEG（默认是 JPEG 字节，API 也接受 Base64）。连接与握手代码见末尾的串联示例。

```Python
def send_observation(api_ws, payload):
    # 完整 payload 包含 embodiment、normalization、instruction、observation。
    api_ws.send(pack(payload))
```

## 获得API 的预测轨迹

对应第一节的 API 出参。发送一次请求后读取一次响应；正常响应中的 actions\.left\_ee / right\_ee 各含 32 帧位置、RPY 和夹爪值。例如左臂第 0 帧位置为 reply\["actions"\]\["left\_ee"\]\["position"\]\[0\]。首轮预热的接收等待设为 60 秒。

```Python
def receive_prediction(api_ws):
    reply = unpack(api_ws.recv(timeout=TIMEOUT))
    if not isinstance(reply, dict):
        raise ValueError("API reply must be an object")
    # 正常回复的 actions 中包含 left_ee 和 right_ee 两臂轨迹。
    # 错误回复：reply["error"]，交给后续步骤原样返回。
    return reply
```

## 对预测轨迹进行处理

按第一节的动作维度和夹爪范围校验模型结果：每臂 position、rotation\_rpy 为 \[32, 3\]，gripper 为 \[32\]。本例用校验演示后处理，通过后保留完整轨迹；API 错误回复原样传递，校验失败则结束本次转发会话。

```Python
def process_prediction(reply, expected_embodiment):
    if "error" in reply:
        return reply
    if reply.get("embodiment") != expected_embodiment:
        raise ValueError("embodiment mismatch")
    gripper_max = {
        "quanta_x1_pro": 1.526,
        "quanta_x1_pro/gripper-g": 1.526,
        "quanta_x1_pro/gripper-h": 4.6,
        "teletwin_desktop/gripper-g": 1.526,
        "teletwin_desktop/gripper-h": 4.6,
    }[expected_embodiment]
    for arm in ("left_ee", "right_ee"):
        block = reply["actions"][arm]
        for key, shape in (("position", (32, 3)), ("rotation_rpy", (32, 3)), ("gripper", (32,))):
            value = np.asarray(block[key], dtype=float)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"invalid actions: {arm}.{key}")
            if key == "gripper" and ((value < 0).any() or (value > gripper_max).any()):
                raise ValueError(f"gripper out of range: {arm}")
    return reply  # 保留完整 32 帧、双臂对应关系及其他响应字段。
```

## 下发预测轨迹到 机器端 client

对应第二节的 client 接收格式。将上一步的完整回复重新编码并返回原 client 连接；client 按第三、四节配置解析、插值和执行动作，随后发来新的观测。此处保留左右臂相同下标的对应关系，返回全部 32 帧。

```Python
def return_prediction(client_ws, reply):
    client_ws.send(pack(reply))
    # 下一轮观测仍由 client 采集，并通过同一连接发来。
```

## 启动与接入示例

把六步串成一个持续运行的调用循环：先连接 API 并把 metadata 转给 client，再处理每一轮实时观测和动作。机器人任务指令由下面的第四节启动命令传入。

```Python
def handle_client(client_ws):
    headers = {"Authorization": f"Bearer {API_KEY}"} if API_KEY else None
    try:
        with connect(
            API_URL, additional_headers=headers, proxy=None,
            open_timeout=30, close_timeout=2, max_size=MAX_SIZE,
            ping_interval=None, compression=None,
        ) as api_ws:
            # 先读取第一节规定的 metadata，再把握手回复转给 client。
            metadata_frame = api_ws.recv(timeout=TIMEOUT)
            metadata = unpack(metadata_frame)
            if not isinstance(metadata, dict) or "error" in metadata:
                raise ValueError("invalid API handshake")
            client_ws.send(metadata_frame)

            while True:
                request = receive_observation(client_ws)              # 1. client 观测
                payload = process_observation(request)                 # 2. 准备请求
                send_observation(api_ws, payload)                      # 3. 调用 API
                prediction = receive_prediction(api_ws)                # 4. 获取动作
                reply = process_prediction(prediction, payload["embodiment"])  # 5. 校验
                return_prediction(client_ws, reply)                    # 6. 返回 client
                print("error returned" if "error" in reply else "chunk returned", flush=True)
    except ConnectionClosed:
        pass
    except Exception as exc:
        print(f"Example failed: {type(exc).__name__}; stop client inference.", flush=True)
        client_ws.close(code=1011, reason="Invalid data or API failure")


if __name__ == "__main__":
    host = os.environ.get("HARNESS_HOST", "0.0.0.0")
    port = int(os.environ.get("HARNESS_PORT", "8001"))
    try:
        with serve(handle_client, host, port, max_size=MAX_SIZE,
                   ping_interval=None, compression=None) as server:
            print(f"Harness listening on {host}:{port}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        print("Example exited; confirm client inference is stopped.")
```

1\. 在自己的电脑上进入 harness\_example\.py 所在目录，执行以下命令。执行 read 后输入分配的 API key 并按回车，输入内容不回显；看到 Harness listening on 0\.0\.0\.0:8001 表示服务已监听。

```Bash
export WALLX_ENDPOINT="wss://maas-api.x2robot.com/v1/vla/wallx"
export HARNESS_HOST="0.0.0.0"
export HARNESS_PORT="8001"
read -r -s WALLX_API_KEY
export WALLX_API_KEY
python3 harness_example.py
```

2\. 按第四节进入机器人 client 容器。假设上述电脑 IP 为 192\.168\.1\.20，使用以下 Desktop 同步命令；请替换成机器人可访问的实际电脑 IP。API key 由中间层连接 API 时使用，这条 client 命令不配置云端 api\_key。

```Bash
bash /opt/xr/bot/x2robot_client/share/x2robot_client/scripts/start_desktop.sh \
  --attach \
  --model-address ws://192.168.1.20:8001 \
  --infer-type sync \
  --instruction "put the spoon into the bowl" \
  --embodiment teletwin_desktop/gripper-g \
  --infer-params '{"action_horizon":32,"control_dt":0.005,"interpolate_multiplier":7,"async_params":{"api_schema":"public_v2","normalization":"provided","algorithm":"sync"}}' \
  --home-on-stop
```

这条命令沿用第四节的执行参数，并显式设置 public\_v2 和 provided。“put the spoon into the bowl”随 client 观测进入 API 请求，API 返回动作后交回同一 client 执行；之后持续获取新观测并重复调用。chunk returned 表示一轮动作已返回，任务是否完成需结合实际行为判断。停止与回零按第四节操作，先结束 client 推理，再退出示例程序。
