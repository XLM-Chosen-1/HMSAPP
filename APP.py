from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
import numpy as np

# ============ 1. 路径和文件配置 ============
APP_DIR = Path(__file__).parent

# 6个重金属模型文件
MODEL_FILES = {
    'Pb': APP_DIR / "pb_xgb_model.pkl",
    'Cr': APP_DIR / "cr_rf_model.pkl",
    'Cu': APP_DIR / "cu_rf_model.pkl",
    'Ni': APP_DIR / "ni_rf_model.pkl",
    'Zn': APP_DIR / "zn_rf_model.pkl",
    'Cd': APP_DIR / "cd_xgb_model.pkl"
}

# 参考数据文件（可选，用于展示历史数据）
DATA_PATH = APP_DIR / "data.xlsx"

# 37个特征变量（固定顺序）
FEATURE_COLUMNS = [
    "PP", "PD", "UP", "GDP", "GPC", "TOVOTPI", "TOVOTSI", "TOVOTTI",
    "OVPI", "FOV", "OVAH", "FIOV", "AT", "TP", "NOCO", "SHEEP",
    "PO", "FA", "NFA", "PA", "AP", "ACFA", "PU", "IOVADS", "IWD",
    "ISDE", "INOE", "ISPE", "RC", "PVO", "RAT", "HPT", "WAT",
    "VOFT", "RAI", "HIG", "WTR"
]

# 重金属名称（用于显示）
HEAVY_METALS = ['Pb', 'Cr', 'Cu', 'Ni', 'Zn', 'Cd']

# ============ 2. 特征参数范围（用于滑块） ============
FEATURE_STATS = {
    "PP": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "PD": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "UP": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "GDP": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "GPC": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "TOVOTPI": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "TOVOTSI": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "TOVOTTI": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "OVPI": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "FOV": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "OVAH": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "FIOV": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "AT": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "TP": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "NOCO": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "SHEEP": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "PO": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "FA": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "NFA": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "PA": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "AP": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "ACFA": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "PU": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "IOVADS": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "IWD": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "ISDE": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "INOE": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "ISPE": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "RC": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "PVO": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "RAT": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "HPT": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "WAT": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "VOFT": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "RAI": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "HIG": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001},
    "WTR": {"min": 0.000, "default": 0.000, "max": 9999999999999999999999999999999999.000, "step": 0.001}
}

# ============ 3. Streamlit页面配置 ============
st.set_page_config(
    page_title="6种重金属预测系统",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS样式
st.markdown("""
    <style>
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }
    div[data-testid="stMetric"] {
        border: 1px solid #d8dee9;
        border-radius: 8px;
        padding: 1rem;
        background: #fbfcfe;
    }
    .small-note {
        color: #5f6b7a;
        font-size: 0.92rem;
    }
    .prediction-card {
        background: #f0f4f8;
        border-radius: 10px;
        padding: 1.5rem;
        margin: 0.5rem 0;
    }
    .metal-pb { color: #2c3e50; font-weight: bold; }
    .metal-cr { color: #27ae60; font-weight: bold; }
    .metal-cu { color: #e67e22; font-weight: bold; }
    .metal-ni { color: #2980b9; font-weight: bold; }
    .metal-zn { color: #8e44ad; font-weight: bold; }
    .metal-cd { color: #c0392b; font-weight: bold; }
    </style>
""", unsafe_allow_html=True)


# ============ 4. 加载模型函数 ============
@st.cache_resource(show_spinner=False)
def load_models():
    """加载所有6个重金属模型"""
    models = {}
    for metal, model_path in MODEL_FILES.items():
        if model_path.exists():
            try:
                models[metal] = joblib.load(model_path)
                st.sidebar.success(f"✅ {metal} 模型已加载")
            except Exception as e:
                st.sidebar.error(f"❌ {metal} 模型加载失败: {e}")
                models[metal] = None
        else:
            st.sidebar.warning(f"⚠️ {metal} 模型文件不存在: {model_path.name}")
            models[metal] = None
    return models


@st.cache_data(show_spinner=False)
def load_reference_data():
    """加载参考数据（可选）"""
    if not DATA_PATH.exists():
        return pd.DataFrame(columns=FEATURE_COLUMNS)
    return pd.read_excel(DATA_PATH)


def predict_heavy_metals(models, frame: pd.DataFrame) -> pd.DataFrame:
    """使用所有模型预测6种重金属"""
    # 确保特征列正确
    clean_frame = frame.loc[:, FEATURE_COLUMNS].copy()

    predictions = {}
    for metal, model in models.items():
        if model is not None:
            pred = model.predict(clean_frame)
            predictions[metal] = pred
        else:
            predictions[metal] = [np.nan] * len(clean_frame)

    return pd.DataFrame(predictions)


def read_uploaded_table(uploaded_file) -> pd.DataFrame:
    """读取上传的文件（CSV或Excel）"""
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(uploaded_file)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(uploaded_file)
    raise ValueError("仅支持 CSV 和 Excel 文件")


def missing_features(frame: pd.DataFrame) -> list[str]:
    """检查缺失的特征列"""
    return [col for col in FEATURE_COLUMNS if col not in frame.columns]


# ============ 5. 主程序 ============
# 加载模型
st.sidebar.title("🧪 模型状态")
models = load_models()

# 检查模型是否全部加载成功
if all(model is None for model in models.values()):
    st.error("❌ 没有找到任何模型文件，请先训练并保存模型！")
    st.stop()

# 加载参考数据
reference_df = load_reference_data()

# ============ 6. 页面标题 ============
st.title("🧪 6种重金属含量预测系统")
st.caption("基于 37 个环境特征变量，同时预测 Pb、Cr、Cu、Ni、Zn、Cd 的含量")

# 显示模型状态
col1, col2, col3 = st.columns(3)
loaded_count = sum(1 for m in models.values() if m is not None)
col1.metric("已加载模型", f"{loaded_count}/6")
col2.metric("输入特征数", len(FEATURE_COLUMNS))
col3.metric("目标重金属数", 6)

# 显示模型详情
with st.expander("📊 模型详情"):
    model_info = pd.DataFrame({
        "重金属": HEAVY_METALS,
        "模型类型": ["XGB" if m in ['Pb', 'Cd'] else "RF" for m in HEAVY_METALS],
        "状态": ["✅ 已加载" if models.get(m) is not None else "❌ 未加载" for m in HEAVY_METALS]
    })
    st.dataframe(model_info, use_container_width=True)

# ============ 7. 主选项卡 ============
tab_single, tab_batch, tab_data = st.tabs(["📝 单样本预测", "📊 批量预测", "📋 数据预览"])

# ============ 7.1 单样本预测 ============
with tab_single:
    # 获取默认值
    if not reference_df.empty:
        sample_index = st.slider("选择一个历史样本作为初始值", 0, len(reference_df) - 1, 0)
        sample_values = reference_df.loc[sample_index, FEATURE_COLUMNS].to_dict()
    else:
        sample_values = {name: stats["default"] for name, stats in FEATURE_STATS.items()}

    st.markdown("#### 输入37个环境特征变量")

    with st.form("single_prediction_form"):
        values = {}
        # 分4列显示
        columns = st.columns(4)
        for idx, feature in enumerate(FEATURE_COLUMNS):
            stats = FEATURE_STATS[feature]
            default_value = float(sample_values.get(feature, stats["default"]))
            with columns[idx % 4]:
                values[feature] = st.number_input(
                    feature,
                    min_value=float(stats["min"]),
                    max_value=float(stats["max"]),
                    value=default_value,
                    step=float(stats["step"]),
                    format="%.3f",
                    key=f"single_{feature}"
                )

        submitted = st.form_submit_button("🔮 预测6种重金属含量", use_container_width=True, type="primary")

    if submitted:
        input_df = pd.DataFrame([values], columns=FEATURE_COLUMNS)
        predictions_df = predict_heavy_metals(models, input_df)

        # 显示预测结果
        st.markdown("#### 📊 预测结果")

        # 创建6个指标卡片
        cols = st.columns(6)

        for idx, metal in enumerate(HEAVY_METALS):
            value = predictions_df.iloc[0][metal]
            if pd.notna(value):
                with cols[idx]:
                    st.metric(
                        label=f"**{metal}**",
                        value=f"{value:.3f}",
                        delta=None
                    )
            else:
                with cols[idx]:
                    st.metric(
                        label=f"**{metal}**",
                        value="N/A",
                        delta=None
                    )

        # 显示详细结果表格
        result_display = input_df.copy()
        for metal in HEAVY_METALS:
            result_display[metal] = predictions_df[metal].round(3)

        st.dataframe(result_display, use_container_width=True)

        # 下载按钮
        csv = result_display.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "📥 下载预测结果",
            data=csv,
            file_name="heavy_metals_prediction.csv",
            mime="text/csv",
            use_container_width=True
        )

# ============ 7.2 批量预测 ============
with tab_batch:
    st.markdown("#### 上传包含37个特征变量的文件")
    st.info("支持 CSV 或 Excel 格式，文件需包含所有37个特征列")

    uploaded_file = st.file_uploader(
        "选择文件",
        type=["csv", "xlsx", "xls"],
        help="文件必须包含所有37个特征变量"
    )

    if uploaded_file is not None:
        try:
            batch_df = read_uploaded_table(uploaded_file)
            missing = missing_features(batch_df)

            if missing:
                st.error(f"❌ 缺少 {len(missing)} 个特征变量：" + ", ".join(missing[:10]))
                if len(missing) > 10:
                    st.error(f"... 还有 {len(missing) - 10} 个缺失")
            else:
                # 进行预测
                with st.spinner("🔄 正在预测，请稍候..."):
                    predictions_df = predict_heavy_metals(models, batch_df)

                # 合并结果
                result_df = batch_df.copy()
                for metal in HEAVY_METALS:
                    result_df[metal] = predictions_df[metal]

                st.success(f"✅ 预测完成！共 {len(result_df):,} 条记录")

                # 显示结果统计
                st.markdown("#### 📊 预测结果统计")
                stats_cols = st.columns(6)
                for idx, metal in enumerate(HEAVY_METALS):
                    with stats_cols[idx]:
                        if not predictions_df[metal].isna().all():
                            st.metric(
                                label=metal,
                                value=f"{predictions_df[metal].mean():.3f}",
                                delta=f"±{predictions_df[metal].std():.3f}"
                            )
                        else:
                            st.metric(label=metal, value="N/A")

                # 显示结果表格（保留3位小数）
                st.markdown("#### 📋 详细结果")
                result_df_display = result_df.copy()
                for metal in HEAVY_METALS:
                    result_df_display[metal] = result_df_display[metal].round(3)
                st.dataframe(result_df_display, use_container_width=True, height=400)

                # 可视化
                st.markdown("#### 📈 预测值分布")
                chart_data = predictions_df[HEAVY_METALS].round(3)
                st.bar_chart(chart_data.head(50))

                # 下载按钮（保留3位小数）
                csv = result_df_display.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    "📥 下载批量预测结果",
                    data=csv,
                    file_name="batch_heavy_metals_predictions.csv",
                    mime="text/csv",
                    use_container_width=True,
                    type="primary"
                )

        except Exception as exc:
            st.error(f"❌ 批量预测失败：{exc}")

# ============ 7.3 数据预览 ============
with tab_data:
    if reference_df.empty:
        st.info("📁 未找到参考数据文件 (data.xlsx)")
        st.markdown("""
        **提示**：您可以创建 `data.xlsx` 文件放在应用目录下，用于：
        - 在单样本预测中快速加载历史数据
        - 查看特征变量的统计信息
        """)
    else:
        st.markdown("#### 📋 参考数据")
        st.dataframe(reference_df, use_container_width=True, height=400)

        st.markdown("#### 📊 特征变量统计")
        stats_df = reference_df[FEATURE_COLUMNS].agg(["min", "median", "max", "mean", "std"]).T
        stats_df = stats_df.round(3)
        st.dataframe(stats_df, use_container_width=True)

        # 显示特征相关性热图（可选）
        st.markdown("#### 🔥 特征相关性")
        st.info("💡 显示前10个特征的相关性矩阵")
        if len(reference_df) > 10:
            corr_data = reference_df[FEATURE_COLUMNS[:10]].corr().round(3)
            st.dataframe(corr_data, use_container_width=True)

# ============ 8. 侧边栏信息 ============
with st.sidebar:
    st.markdown("---")
    st.markdown("### 📋 特征列表")
    for i, feature in enumerate(FEATURE_COLUMNS, 1):
        st.caption(f"{i:2d}. {feature}")

    st.markdown("---")
    st.markdown("### ℹ️ 使用说明")
    st.markdown("""
    1. **单样本预测**：手动输入37个特征值
    2. **批量预测**：上传CSV/Excel文件
    3. **数据预览**：查看历史数据统计
    """)

    st.markdown("---")
    st.markdown("### 📌 模型信息")
    st.caption(f"模型数量: {loaded_count}/6")
    st.caption(f"特征数: {len(FEATURE_COLUMNS)}")
    st.caption(f"目标变量: {', '.join(HEAVY_METALS)}")