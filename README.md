# Open-AutoGLM

<div align="center">
<img src="resources/logo.svg" width="20%"/>
</div>

## 说明

这个仓库已经收口为 Android-only 的个人二次开发版本。

现在只保留两条主链路：

1. 按官方教程配置模型接口和 Android 设备
2. 使用 `python main.py "任务"` 走原 Android agent 执行链
3. 使用 `python main.py --plan "任务"` 只看首轮 planner 原始输出

你现在能直接看到两件事：

- `--plan` 下自然语言任务被整理成了什么计划
- 正常执行链下 Android agent 如何接管任务执行

## 当前保留的入口

- [main.py](/e:/Agent_learning/Open-AutoGLM-main/main.py)：唯一主入口
- [phone_agent/cli/android.py](/e:/Agent_learning/Open-AutoGLM-main/phone_agent/cli/android.py)：Android 运行总控
- [phone_agent_data.sqlite3](/e:/Agent_learning/Open-AutoGLM-main/phone_agent_data.sqlite3)：当前偏好记忆与任务日志数据库
- [scripts/check_deployment_cn.py](/e:/Agent_learning/Open-AutoGLM-main/scripts/check_deployment_cn.py)：模型连通性检查

## 安装

```bash
pip install -r requirements.txt
pip install -e .
```

## Android 运行要求

- Python `3.10+`
- `ADB` 已安装并加入 `PATH`
- Android 设备已开启开发者模式和 USB 调试
- 设备已启用 `ADB Keyboard`

## 推荐环境变量

- `PHONE_AGENT_BASE_URL`
- `PHONE_AGENT_MODEL`
- `PHONE_AGENT_API_KEY`
- `PHONE_AGENT_DEVICE_ID`

## 正常运行

```bash
python main.py --base-url <BASE_URL> --model <MODEL> --apikey <API_KEY> "你的任务"
```

也可以直接：

```bash
python main.py "打开美团搜索附近的火锅店"
```

## 交互模式

不传任务时会直接进入交互模式，命令行形式仍然是原型的 `python main.py`：

```bash
python main.py
```

如果你想直接用仓库里现成的环境配置启动交互模式，可以运行：

```powershell
powershell -ExecutionPolicy Bypass -File .\start_interactive.ps1
```

## 查看首轮编译效果

只调用 planner，不执行真机动作：

```bash
python main.py --plan "帮我点个黄焖鸡外卖，预算40元左右，先别下单"
```

## 偏好存储

运行时只从 SQLite 读取偏好和任务日志：

- 表 `user_memory`：偏好记忆
- 表 `task_log`：任务轨迹摘要

当前项目是单用户模型，不再设置额外用户标识。

## 模型连通性检查

```bash
python scripts/check_deployment_cn.py --base-url <BASE_URL> --model <MODEL> --apikey <API_KEY>
```

如需自定义消息：

```bash
python scripts/check_deployment_cn.py --base-url <BASE_URL> --model <MODEL> --apikey <API_KEY> --messages-file custom.json
```

## 测试

```bash
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```
