#!/usr/bin/env python
"""Rewrite resume project experiences"""
import sys, os, shutil
sys.stdout.reconfigure(encoding='utf-8')

from docx import Document

# Read from temp (which has latest), write back to both
src = r'D:\2026_AI_agent_projects\rag-agent\backend\_resume_tmp.docx'
doc = Document(src)

# ===== RAG项目 (Para 15-18) =====
doc.paragraphs[15].text = (
    "项目描述：独立实现端到端 RAG 知识库问答系统，嵌入/重排序模型全本地部署，零外部API依赖。"
)

doc.paragraphs[16].text = (
    "1）多格式解析+智能分块：支持PDF/DOCX/MD/TXT/CSV/XLSX六种格式，PDF五级回退管线确保扫描件/印章等极端场景可解析；"
    "Block-Aware分块按段落/表格/代码/列表逐类型处理+贪婪合并，保留文档结构语义。"
)

doc.paragraphs[17].text = (
    "2）双通道混合检索：向量语义通道（ChromaDB+BGE-M3 1024维）与BM25关键词通道通过asyncio.gather并发执行，互补召回；"
    "结果经去重→RRF倒数排名融合（k=60）→BGE-Reranker-v2-m3 Cross-Encoder精排三级后处理，候选从30条精排至top-5。"
)

doc.paragraphs[18].text = (
    "3）全链路可观测：自研Trace模块记录每阶段耗时（改写~500ms/检索~150ms/重排序~90ms/LLM生成~2400ms），"
    "精准定位管线瓶颈；SSE流式推送text/thinking/sources事件，支持推理过程展示。"
)

# ===== LoRA项目 (Para 21-24) =====
doc.paragraphs[21].text = (
    "项目描述：独立完成数据集构建→QLoRA微调→训练优化→自动化评估全链路，搭建覆盖电商/酒店/餐饮/旅游/交通多领域客服模型。"
)

doc.paragraphs[22].text = (
    "1）多领域数据集：整合ECD电商、CrossWOZ多场景任务、BELLE通用指令三类数据，5:3:2混合采样，构建1w条指令集，"
    "经去重/噪声过滤/格式标准化。"
)

doc.paragraphs[23].text = (
    "2）QLoRA迭代优化：V1（2k ECD）→V3（1w 多领域），BERTScore F1从0.20提升至0.49（+140%），验证集违规率0%；"
    "采用BitsAndBytes 4bit量化+LoRA(r=16)，仅训练0.92%参数。"
)

doc.paragraphs[24].text = (
    "3）三维度评估体系：BERTScore语义匹配+ROUGE-L关键词覆盖+正则敏感词安全检测。"
)

# Save temp
tmp = r'D:\2026_AI_agent_projects\rag-agent\backend\_resume_tmp.docx'
doc.save(tmp)
print("简历项目经历已重写完成")
print()

# Print for verification
doc2 = Document(tmp)
for i in [15,16,17,18,21,22,23,24]:
    print(f'[Para {i}] {doc2.paragraphs[i].text}')
    print()
