# Universal Multi-Bot Agent Space（通用多 Bot 智能体中转空间）

> **[English](./README.md)** | **[简体中文教程](./README_ZH.md)** | **[更新日志 (Changelog)](./CHANGELOG.md)**

基于 **FastAPI + Gradio + Turso Cloud SQLite** 构建的轻量级、纯 CPU、多机器人多性格 AI 智能体运行平台。  
支持在**单一容器**内同时运行多个完全独立的 QQ 机器人 / 微信 / Web Agent，实现**短期对话、长期事实记忆与自主定时任务 100% 物理隔离**。

---

## 🌟 核心特性

1. **真正的多 Bot 与多人格物理隔离（`persona_id` 分区）**
   - 可在同一服务内绑定多个 QQ 官方机器人（独立 `AppID` + `AppSecret`），通过独立路由（`/webhook/qq/assistant`、`/webhook/qq/companion`）或请求头 `X-Bot-Appid` 自动分流（`/webhook/qq`）。
   - 每个机器人的短期对话（`chat_sessions`）、长期记忆（`user_facts`）与定时任务（`scheduled_tasks`）均按 `persona_id` 严格隔离，绝不串聊、绝不记忆混淆。
2. **三层记忆架构**
   - **第一层（置顶用户印象 `user_impressions`）**：包含永久置顶的 `core_profile`（核心死档案）与每累计 10 次事实更新自动重写润色的 `dynamic_impression`（动态活印象）。
   - **第二层（向量化长期记忆 + 语义合并 `user_facts`）**：基于 `baai/bge-m3`（1024 维 float32 `BLOB`）实现语义余弦检索 + 最新时间线混合召回，并在写入时对相似度 `>= 0.82` 的旧事实自动合并覆盖。
   - **第三层（中期滚动摘要 + 20 条滑动窗口 `session_summaries`）**：将滑出 10 轮窗口的对话实时压缩为 150~200 字滚动摘要（超过 12 小时自动翻篇失效），配合最近 20 条原文窗口与无感时间流逝感知，兼顾连贯性与低 Token 消耗。
3. **三级大模型容灾链、供应商锁定与原生多模态识图**
   - **Tier 1（首选）**：OpenRouter（`z-ai/glm-5.3-flash`，原生文本 + 图片视觉理解，支持通过 `OPENROUTER_PROVIDER` 与 `OPENROUTER_ALLOW_FALLBACKS` 锁定推理供应商）
   - **Tier 2（备选）**：NVIDIA NIM（`deepseek-ai/deepseek-v4.1-flash`）
   - **Tier 3（兜底）**：OpenRouter 兜底 + 可选 Google Gemini 视觉兜底
   - 支持分人格独立 `temperature` 配置，并自动清理模型 `<think>` 思考过程标签。
4. **自然语言自主定时任务与全网实时检索简报**
   - 直接在聊天中说 *“明天早上8点提醒我查邮件”*、*“每天发两条消息：上午和傍晚各一次”*、*“每天下午搜一下最新科技新闻”*、*“取消定时提醒”*，大模型会自动生成结构化任务写入数据库。
   - 内置**历史日期防死循环校准**、**每日同点任务去重**、单轮多任务 JSON 数组解析、免 Key 全网搜索（Google News & Bing RSS）以及统一时区锁定（默认 `Asia/Tokyo` UTC+9，可通过环境变量修改）。
5. **纯 CPU 低功耗运行（30 分钟巡检周期）**
   - 默认每 **30 分钟（1800 秒）** 执行一次轻量心跳与任务巡检，大幅降低数据库请求与云平台封控风险。
   - 全程不消耗本地 GPU 算力；`app.py` 保留了未调用的 `@spaces.GPU` 哑函数钩子以兼容 Hugging Face ZeroGPU 容器启动校验。
6. **四标签页 Gradio 运维控制台**
   - 跨平台实时聊天与图文识图测试
   - 按人格筛选的两层记忆实时监控面板
   - 自主定时任务查看、创建、强制立即触发与删除面板
   - 系统健康度、TTS 语音测试（硅基流动 SiliconFlow / 免费 Edge-TTS）与 Webhook 接入文档

---

## 📁 项目结构

```text
├── app.py                 # FastAPI Webhook、心跳/定时调度循环、Gradio 控制台入口
├── agent.py               # 三级模型容灾、多模态识图、任务指令解析、事实异步提炼
├── config.py              # 多人格注册表、时区锁定、环境变量与模型配置
├── db.py                  # Turso Cloud SQLite 客户端（含本地 SQLite 容灾与任务去重）
├── qq_client.py           # QQ 官方机器人 OAuth2 鉴权、Ed25519 OpCode 13 签名与分流缓存
├── search_tool.py         # 免 API Key 网络检索（Google News + Bing RSS）
├── tts.py                 # SiliconFlow TTS + Edge-TTS 备用合成
├── discord_client.py      # 可选 Discord Interactions Webhook 与 Gateway 客户端
├── personas/
│   ├── assistant.txt      # 人格示例 A（理性高效工作与技术助理）
│   └── companion.txt      # 人格示例 B（温暖幽默日常陪伴伙伴）
├── .env.example           # 环境变量配置模板
├── requirements.txt       # Python 生产依赖
├── README.md              # 英文说明文档
└── README_ZH.md           # 中文说明文档（本文件）
```

---

## 🚀 保姆级部署教程

### 第一步：创建 Turso 云端数据库（免费额度即可）

1. 前往 [Turso](https://turso.tech/) 注册账号并创建一个数据库。
2. 获取你的 **Database URL**（格式：`libsql://<数据库名>.turso.io`）和 **Auth Token**（执行 `turso db tokens create <数据库名>`）。
   > *注：如果本地测试时不填 `TURSO_DB_URL`，系统会自动降级使用本地 `agent_memory.db` SQLite 文件。*

### 第二步：配置环境变量 / Space Secrets

复制 `.env.example` 为 `.env`（本地运行），或前往 **Hugging Face Space -> Settings -> Variables and secrets** 加密填入以下变量（**切勿把任何明文密钥直接写进 Git 仓库代码**）：

| 变量名 | 是否必填 | 说明 |
| :--- | :---: | :--- |
| `WEB_USERNAME` / `WEB_PASSWORD` | 必填 | Gradio 网页控制台登录账号密码 |
| `API_SECRET_KEY` | 必填 | 调用 `/api/chat` 等 REST 接口的 `X-Agent-Secret` 密钥 |
| `OPENROUTER_API_KEY` | 必填 | Tier 1 主模型与视觉模型 API Key |
| `TURSO_DB_URL` / `TURSO_AUTH_TOKEN` | 推荐 | Turso 云端持久化数据库地址与令牌 |
| `PUBLIC_BASE_URL` | 推荐 | 部署后的公网 HTTPS 域名（如 `https://your-space.hf.space`） |
| `QQ_APP_ID` / `QQ_BOT_SECRET` | 机器人 1 | 第一个 QQ 机器人凭证（默认绑定 `assistant`） |
| `QQ_BOT_2_APP_ID` / `QQ_BOT_2_SECRET` | 机器人 2 | 第二个 QQ 机器人凭证（默认绑定 `companion`） |
| `TZ` / `APP_TIMEZONE_OFFSET_HOURS` | 可选 | 时区锁定（默认 `Asia/Tokyo` / `9`，北京时间可改为 `Asia/Shanghai` / `8`） |
| `HEARTBEAT_INTERVAL_SECONDS` | 可选 | 数据库心跳检测周期（默认 `1800` 秒 = 30 分钟） |
| `SCHEDULER_INTERVAL_SECONDS` | 可选 | 计划任务到期巡检周期（默认 `1800` 秒 = 30 分钟） |

### 第三步：启动与部署

#### 方式 A：部署到 Hugging Face Spaces
1. 在 Hugging Face 新建一个 **Gradio** SDK 的 Space。
2. 将本项目推送到你的 Space Git 仓库。
3. 在 Space **Settings -> Variables and secrets** 中填入第二步的密钥变量。
4. 等待状态变为 `Running` 后，访问 `https://<你的空间域名>.hf.space/health` 确认返回 `"status": "healthy"`。

#### 方式 B：本地 / 云服务器运行
```bash
pip install -r requirements.txt
# 加载 .env 中的环境变量后启动：
uvicorn app:app --host 0.0.0.0 --port 7860
```

### 第四步：接入 QQ 开放平台 Webhook

登录 [QQ 开放平台](https://q.qq.com/)，进入对应机器人的管理后台：
1. 打开 **开发设置 -> 事件订阅与回调**。
2. 将接入方式从 `WebSocket` 切换为 **`Webhook`**。
3. 分别填写对应机器人的专属回调地址：
   - 机器人 A（`assistant`）：`https://<你的公网域名>/webhook/qq/assistant`
   - 机器人 B（`companion`）：`https://<你的公网域名>/webhook/qq/companion`
4. 在下方 **接收事件配置** 中务必勾选所需事件（如单聊 **`C2C_MESSAGE_CREATE`**、群聊 `@机器人` **`GROUP_AT_MESSAGE_CREATE`**，或选“全部接收”），点击右上角 **保存** 完成 Ed25519 校验。
   > **关于沙箱与正式环境的重要提示**：Hugging Face 等容器平台使用动态出口 IP，腾讯**正式环境接口**会校验 IP 白名单，而**沙箱环境（`sandbox.api.sgroup.qq.com`）**无需配置 IP 白名单即可直接收发消息。调试阶段请在 **开发设置 -> 沙箱配置** 中添加你的测试 QQ 号或测试群。

### 第五步：自由扩充更多机器人人格

1. 在 `personas/` 目录下新建人设文件（例如 `personas/maid.txt`）。
2. 在环境变量 / HF Secrets 中添加该机器人的 `QQ_MAID_APP_ID` 和 `QQ_MAID_SECRET`。
3. 在 `config.py` 的 `PERSONAS` 字典里新增一行登记。
4. 重启服务后，Gradio 控制台下拉框与专属 Webhook `/webhook/qq/maid` 将自动生效！

---

## 📡 REST API 接口说明

除 `/health` 外，受保护接口需在请求头携带 `X-Agent-Secret: <API_SECRET_KEY>`：

- `GET /health` *(公开)* — 查看数据库延迟、运行模型、当前锁定本地时间、心跳与调度器状态。
- `POST /api/chat` — 直接发起对话（支持指定 `persona_id` 与多模态图片 `image_urls`）：
  ```json
  {
    "message": "帮我明天上午9点提醒我看邮件",
    "platform": "web",
    "user_id": "owner",
    "persona_id": "assistant"
  }
  ```
- `GET /api/facts?master_user_id=owner&persona_id=assistant` — 查询指定人格的长期事实记忆列表。
- `POST /api/facts/extract?master_user_id=owner&persona_id=assistant` — 手动触发溢出对话事实提炼。

---

## 📄 开源协议

MIT License
