# 实验二Local Multimodal AI Agent

本项目实现本地论文语义搜索、论文主题分类整理和以文搜图。默认不需要训练模型，首次运行会从 Hugging Face 下载模型。

## 模型与实现

- 论文文本向量：`sentence-transformers/all-MiniLM-L6-v2`
- 图像/文本共同向量：`openai/clip-vit-base-patch32`
- 向量存储：`database/paper_db/*.npy` 与 `database/image_db/*.npy`，无需启动数据库服务
- PDF 解析：`pypdf`

## 代码文件功能说明

项目代码按“命令行入口、配置、模型封装、索引与业务逻辑”划分：

| 文件 | 功能说明 |
| --- | --- |
| `main.py` | 命令行入口。定义 `index_papers`、`index_images`、`search_paper`、`search_image`、`add_paper` 和 `organize_papers` 等子命令，解析参数并调用对应模块。 |
| `config.py` | 全局配置。读取项目根目录、数据目录、数据库目录、输出目录、模型名称以及文本分块参数，并自动创建所需目录。 |
| `modules/__init__.py` | 模块包初始化文件，用于标识 `modules` 为 Python 包。 |
| `modules/text_embedding.py` | 论文文本向量化。加载 Sentence-Transformers 文本模型，并将论文片段或搜索问题转换为归一化向量；模型会缓存，避免重复加载。 |
| `modules/image_embedding.py` | 图像和文本的 CLIP 向量化。加载 CLIP 模型，将图片转换为图像向量，将文字查询转换为文本向量，并进行归一化处理。 |
| `modules/pdf_parser.py` | PDF 文本解析与分块。使用 `pypdf` 按页提取文本，再按照 `CHUNK_SIZE` 和 `CHUNK_OVERLAP` 将页面文本切分为可检索的片段。 |
| `modules/paper_search.py` | 论文索引与语义搜索。批量读取 PDF、生成文本向量并保存到 `database/paper_db/`；搜索时计算问题向量与论文片段向量的相似度，返回文件、页码、文本和分数。 |
| `modules/image_search.py` | 图片索引与以文搜图。批量读取图片并保存 CLIP 图像向量到 `database/image_db/`；搜索时将文字转换为 CLIP 文本向量，返回最相似的图片路径和分数。 |
| `modules/paper_classifier.py` | 论文主题分类与整理。把论文全文向量与主题名称向量进行相似度比较，选择得分最高的主题，并将 PDF 复制到对应主题目录。 |

### 主要调用关系

`main.py` 负责接收命令，`config.py` 提供路径和参数；论文相关功能主要经过 `pdf_parser.py` 和 `text_embedding.py`，图片相关功能主要经过 `image_embedding.py`，最后由 `paper_search.py`、`image_search.py` 或 `paper_classifier.py` 完成具体业务。

## Linux 安装

```bash
cd /mnt/datadisk0/yinjingyi/experiment2
conda activate <你的环境>
pip install -r requirements.txt
export EXPERIMENT2_ROOT=/mnt/datadisk0/yinjingyi/experiment2
```

## 使用

```bash
python main.py index_papers data/papers
python main.py index_images data/coco128/images/train2017
python main.py search_paper "Transformer 的核心架构是什么？" --top-k 5
python main.py search_image "a sunset by the sea" --top-k 5
python main.py add_paper data/test-papers/1810.04805v2.pdf --topics "Computer Vision, Natural Language Processing, Multimodal Learning, Generative Models, Reinforcement Learning, Embodied Intelligence"
python main.py organize_papers data/papers --topics "Computer Vision,Natural Language Processing,Multimodal Learning,Generative Models,Reinforcement Learning,Embodied Intelligence"
```
## 分阶段测试

1. 先只测试 PDF 解析：确认 `pypdf` 能从 PDF 提取文本，并检查是否存在扫描版 PDF（扫描版需要 OCR，当前版本不包含 OCR）。
2. 用 1--2 篇论文运行 `index_papers`，确认生成 `database/paper_db/metadata.json` 和 `vectors.npy`。
3. 用 `search_paper "attention mechanism"` 检查结果文件、页码和相似度。
4. 用 2--3 张图片运行 `index_images`，再执行 `search_image "a dog"`；确认生成 `database/image_db/` 文件。
5. 最后对27篇论文和 128 张图片建索引，并分别截取索引、搜索、分类后的目录结构，放入 `demo/screenshots/`。

首次运行会下载模型。可用本地目录替代模型名：

```bash
export TEXT_MODEL=/path/to/all-MiniLM-L6-v2
export IMAGE_MODEL=/path/to/clip-vit-base-patch32
```
