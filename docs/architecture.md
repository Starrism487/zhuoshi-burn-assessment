# 架构与代码导览

V4 对首次输入先做图像解码和技术质量检查，再在本机计算 BiomedCLIP 向量。相似病例检索和线性分类器使用同一份图像向量，分别产出检索参考与分级候选。若输入与当前发布版本的既有记录匹配，则可以读取该版本的结果。报告展示区分技术质量、分级候选和证据分歧。

```mermaid
flowchart TB
    A["上传图像"] --> B["技术质量检查"]
    B --> C["BiomedCLIP 编码"]
    C --> D["相似病例检索"]
    C --> E["线性分类器"]
    D --> F["结果展示"]
    E --> F
```

| 代码 | 用途 |
| --- | --- |
| [online_image.py](../application/online_image.py) | 图像解码、重新编码与工程质量检查 |
| [online.py](../application/online.py) | 图像向量编码、相似病例检索，以及历史在线方案所用的分析代码 |
| [research_release.py](../application/research_release.py) | 研究版本核验、历史记录匹配、本地推理编排 |
| [product.py](../application/product.py)、[product_ui.py](../application/product_ui.py) | 产品服务与 Streamlit 页面，包括前台、系统维护和研究审计 |
| [product_v4.json](../configs/product_v4.json) | V4 页面与展示配置 |
| [check_image.py](../demo/check_image.py) | 使用现有图像检查模块运行合成样例 |

完整应用依赖私有病例清单、病例参考向量、本地模型与冻结发布资产。仓库中的页面与推理模块供阅读，独立图像检查演示可运行。工程合成图和界面截图仅用于展示交互与技术流程。内部开发实验尚不足以支持临床有效性结论。
