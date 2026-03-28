# AI News Reminder

一个 CLI 工具，帮助 AI 研究者和从业者自动获取并整理最新的 AI 资讯。

## 解决的问题

AI 领域发展极快，每天都有大量新论文、开源项目、公司博客更新。手动筛选这些信息既耗时又容易错过重要内容。

AI News Reminder 帮你自动完成这个工作——只需运行一个命令，就能获得一份结构化的高质量 AI 新闻摘要。

## 功能特性

- **多源聚合** — 自动获取 arXiv 论文、GitHub 热门项目、HuggingFace 热门模型、公司博客 RSS
- **AI 智能处理** — 使用 LLM 过滤低质量内容，生成结构化摘要
- **可配置摘要详细程度** — brief (简洁) / medium (适中) / deep (详细)
- **多语言支持** — 支持中文、英文等多种语言输出
- **灵活的 AI 提供商** — 支持 OpenAI、Anthropic、本地模型 (Ollama)
- **增量模式** — 自动跳过已处理的内容，避免重复
- **自定义数据源** — 支持添加自定义 RSS 订阅源

## 快速开始

### 1. 安装

```bash
# 克隆项目
git clone https://github.com/yourusername/ai-news-reminder.git
cd ai-news-reminder

# 创建虚拟环境 (推荐)
python -m venv .venv

# 激活虚拟环境
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 安装依赖
pip install -e .
```

### 2. 配置

创建 `config.toml` 配置文件：

```toml
days = 5

[ai]
provider = "openai"
model = "gpt-4o-mini"
detail_level = "medium"
language = "zh"

[sources.arxiv]
enabled = true
categories = ["cs.AI", "cs.CL", "cs.LG", "cs.CV"]

[sources.github]
enabled = true
min_stars = 50
languages = ["python"]

[sources.huggingface]
enabled = true

[sources.rss]
enabled = true
```

创建 `.env` 文件添加 API Key：

```bash
# OpenAI
OPENAI_API_KEY=sk-xxx

# 或 Anthropic
# ANTHROPIC_API_KEY=sk-ant-xxx

# 可选：GitHub Token (提升 API 限流)
# GITHUB_TOKEN=ghp_xxx
```

### 3. 运行

```bash
# 基本运行
python -m ai_news_reminder

# 指定天数
python -m ai_news_reminder --days 7

# 查看帮助
python -m ai_news_reminder --help
```

## 使用示例

```
$ python -m ai_news_reminder

Source Results
+-------------+------------+--------+-------+
| Source      | Status     | Items  | Time  |
+-------------+------------+--------+-------+
| arXiv       | Success    | 23     | 12.3s |
| GitHub      | Success    | 18     | 0.8s  |
| HuggingFace | Success    | 30     | 0.4s  |
| AI Blogs    | Partial    | 156    | 2.1s  |
+-------------+------------+--------+-------+

Digest written to: ai_news_2026-03-28.md
```

## 输出示例

生成的文件类似：

```markdown
# AI News Digest

**Date Range:** March 23 - March 28, 2026
**Generated:** March 28, 2026 at 10:30
**Sources:** 127 items from 4 sources

## Papers

### [Transformer Networks for Visual Recognition](https://arxiv.org/abs/xxxx.xxxxx)
- **Authors:** Zhang, Li, Wang
- **Published:** March 25, 2026
- **Source:** arXiv (cs.CV)
- **Summary:** 这篇论文提出了一种新的视觉注意力机制...

## Open Source

### [Awesome-LLM](https://github.com/user/awesome-llm) ⭐ 12,345
- **Language:** Python
- **Updated:** March 26, 2026

## Company Announcements

### [OpenAI GPT-5 Release](https://openai.com/blog/gpt-5)
- **Published:** March 24, 2026
- **Source:** OpenAI Blog
```

## 配置选项

### AI 配置

| 选项 | 说明 | 默认值 |
|------|------|--------|
| `provider` | AI 提供商 (openai/anthropic/ollama) | openai |
| `model` | 使用的模型 | gpt-4o-mini |
| `detail_level` | 摘要详细程度 (brief/medium/deep) | medium |
| `language` | 输出语言代码 (zh/en/ja 等) | en |
| `temperature` | 生成温度 (0.0-2.0) | 0.3 |

### 数据源配置

**arXiv:**
- `categories`: 论文分类列表

**GitHub:**
- `min_stars`: 最小星标数
- `languages`: 编程语言过滤

**自定义 RSS:**
```toml
[sources.rss.custom_feeds]
"HuggingFace Blog" = "https://huggingface.co/blog/feed.xml"
"Meta AI" = "https://ai.meta.com/blog/rss/"
```

## 命令行参数

```
--days N          获取最近 N 天的内容 (默认: 5)
--detail LEVEL   摘要详细程度: brief/medium/deep
--language LANG  输出语言代码
--incremental    增量模式，跳过已处理的内容
--dry-run        仅显示内容，不生成文件
--output PATH    指定输出文件路径
--config FILE    指定配置文件路径
```

## 技术栈

- **Python** 3.12+
- **typer** - CLI 框架
- **Rich** - 终端美化
- **httpx** - HTTP 客户端
- **feedparser** - RSS 解析
- **litellm** - 统一 LLM API
- **pydantic** - 数据验证

## 未来计划 (v0.2+)

### 1. 优化 arXiv 调用
- 申请官方 API Key 提升调用频率限制
- 添加更细粒度的分类过滤

### 2. 扩展数据来源
支持更多自定义来源类型：
- **社交媒体** — Twitter/X 主页、LinkedIn 帖子
- **公司研究主页** — Google Research、Meta AI Research
- **GitHub 用户** — 关注特定开发者的 commit 和项目
- **HuggingFace Spaces** — 有趣的 AI 应用
- **Reddit** — r/MachineLearning、r/LocalLLaMA

### 3. 内容精选与详情
- **Top K 精选** — 用户可配置只输出最重磅的 K 条新闻
- **更详细的描述** — 精选内容生成更丰富的摘要
- **智能排序** — 基于影响力、相关性、时效性综合评分

### 4. 更多功能
- 定时自动运行
- 邮件/通知推送
- 历史记录查询
- 多语言 UI
- Web 界面

---

## 许可证

MIT License

## 贡献

欢迎提交 Issue 和 Pull Request！

如果你对这个项目感兴趣，欢迎 Star 和 Fork！

GitHub: https://github.com/yourusername/ai-news-reminder
