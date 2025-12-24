import streamlit as st
import pandas as pd
import numpy as np
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import string

# 下载必要的NLTK数据
nltk.download('punkt_tab')
nltk.download('stopwords')

# 初始化情感分析器
analyzer = SentimentIntensityAnalyzer()

# 停用词处理
stop_words = set(stopwords.words('english') + list(string.punctuation))

# 中文停用词
chinese_stop_words = {'的', '了', '是', '在', '和', '有', '我', '你', '他', '她', '它', '我们', '你们', '他们', '她们', '它们', '这个', '那个', '这些', '那些', '这里', '那里', '这边', '那边', '时候', '地方', '事情', '东西', '问题', '情况', '方式', '方法', '时间', '空间', '原因', '结果', '开始', '结束', '过程', '目的', '条件', '范围', '程度', '数量', '质量', '性质', '特征', '关系', '结构', '功能', '作用', '意义', '价值', '重要性', '必要性', '可能性', '必然性', '偶然性', '真实性', '虚假性', '正确性', '错误性', '合理性', '不合理性', '有效性', '无效性', '可行性', '不可行性', '适用性', '不适用性', '优点', '缺点', '优势', '劣势', '好处', '坏处', '利', '弊', '长处', '短处', '强', '弱', '大', '小', '多', '少', '高', '低', '长', '短', '宽', '窄', '厚', '薄', '深', '浅', '远', '近', '快', '慢', '好', '坏', '美', '丑', '对', '错', '是', '非', '真', '假', '善', '恶', '优', '劣', '强', '弱', '大', '小', '多', '少', '高', '低', '长', '短', '宽', '窄', '厚', '薄', '深', '浅', '远', '近', '快', '慢', '好', '坏', '美', '丑', '对', '错', '是', '非', '真', '假', '善', '恶', '优', '劣'}

# 应用程序标题
st.title("✨ 轻量级情感分析工具")
st.markdown("---")

# 输入区域
st.subheader("📝 输入文本")
user_input = st.text_area("请输入需要分析的文本（支持用户评论、客服对话记录等）", height=200)

# 分析按钮
if st.button("🔍 开始分析"):
    if user_input.strip():
        with st.spinner('正在分析中...'):
            # 1. 情感倾向分类
            st.subheader("📊 情感倾向分析")
            
            # 使用TextBlob进行情感分析
            tb_analysis = TextBlob(user_input)
            tb_polarity = tb_analysis.sentiment.polarity
            
            # 使用VADER进行情感分析
            vs_analysis = analyzer.polarity_scores(user_input)
            vs_compound = vs_analysis['compound']
            
            # 确定情感倾向
            if tb_polarity > 0.2 or vs_compound > 0.2:
                sentiment = "正面"
                sentiment_color = "green"
            elif tb_polarity < -0.2 or vs_compound < -0.2:
                sentiment = "负面"
                sentiment_color = "red"
            else:
                sentiment = "中性"
                sentiment_color = "blue"
            
            # 显示情感倾向
            st.markdown(f"**情感倾向**: <span style='color:{sentiment_color}; font-size: 24px;'>{sentiment}</span>", unsafe_allow_html=True)
            
            # 2. 情感强度分析
            st.subheader("📈 情感强度分析")
            
            # 计算情感强度
            intensity = abs(tb_polarity) * 100
            vs_intensity = abs(vs_compound) * 100
            avg_intensity = (intensity + vs_intensity) / 2
            
            # 显示情感强度
            st.progress(int(avg_intensity))
            st.markdown(f"**平均情感强度**: {avg_intensity:.1f}%")
            
            # 3. 关键信息提取
            st.subheader("🔑 关键信息提取")
            
            # 分词和预处理
            # 处理中文文本
            import re
            
            # 提取中文单词（基于正则表达式）
            chinese_words = re.findall(r'[\u4e00-\u9fa5]+', user_input)
            
            # 处理英文文本
            english_words = word_tokenize(user_input.lower())
            english_words = [word for word in english_words if word not in stop_words and word.isalpha()]
            
            # 合并中英文单词
            all_words = chinese_words + english_words
            
            # 过滤中文停用词
            filtered_words = [word for word in all_words if word not in chinese_stop_words]
            
            # 使用TF-IDF提取关键词
            if len(filtered_words) > 0:
                vectorizer = CountVectorizer()
                tfidf = TfidfTransformer()
                
                # 转换文本
                X = vectorizer.fit_transform([' '.join(filtered_words)])
                X_tfidf = tfidf.fit_transform(X)
                
                # 获取特征名和TF-IDF值
                feature_names = vectorizer.get_feature_names_out()
                tfidf_values = X_tfidf.toarray()[0]
                
                # 创建关键词DataFrame
                keywords_df = pd.DataFrame({
                    '关键词': feature_names,
                    '重要性': tfidf_values
                })
                
                # 按重要性排序
                keywords_df = keywords_df.sort_values(by='重要性', ascending=False).head(10)
                
                # 显示关键词
                st.dataframe(keywords_df.style.background_gradient(cmap='Blues'))
            else:
                st.info("未检测到有效关键词")
            
            # 4. 详细分析结果
            st.subheader("📋 详细分析结果")
            
            # 显示详细情感分析结果
            detailed_df = pd.DataFrame({
                '指标': ['TextBlob极性', 'VADER复合分数', 'TextBlob主观性'],
                '值': [tb_polarity, vs_compound, tb_analysis.sentiment.subjectivity]
            })
            st.dataframe(detailed_df)
            
            # 显示VADER详细分数
            st.write("**VADER详细分数**:")
            vs_df = pd.DataFrame.from_dict(vs_analysis, orient='index', columns=['分数'])
            st.dataframe(vs_df)
            
            # 5. 分析总结
            st.subheader("📝 分析总结")
            summary = f"""
            - **情感倾向**: {sentiment}
            - **情感强度**: {avg_intensity:.1f}%
            - **文本长度**: {len(user_input)} 个字符
            - **词汇数量**: {len(all_words)} 个词
            """
            st.markdown(summary)
            
            st.success("分析完成！")
    else:
        st.warning("请先输入需要分析的文本！")

# 侧边栏
st.sidebar.title("ℹ️ 关于工具")
st.sidebar.info("""
这是一个面向产品运营与客服人员的轻量级情感分析工具，主要功能包括：

1. **情感倾向分类**: 自动识别文本为正面、负面或中性
2. **情感强度分析**: 量化显示情感表达的强烈程度
3. **关键信息提取**: 自动识别并展示文本中的核心关键词

**使用说明**:
1. 在输入框中粘贴或输入需要分析的文本
2. 点击"开始分析"按钮
3. 查看分析结果

**技术说明**:
- 使用TextBlob和VADER情感分析库
- 结合TF-IDF算法提取关键词
- 支持中英文混合文本分析
""")

# 页脚
st.markdown("---")
st.markdown("💡 提示：本工具适用于快速分析用户反馈、评论、客服对话等文本数据，帮助运营和客服团队高效处理用户反馈信息。")