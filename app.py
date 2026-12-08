"""AI Stock Market Analysis & Prediction System - Streamlit dashboard.
Run:  streamlit run app.py
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.backtest import backtest
from src.data_loader import load_data
from src.indicators import add_indicators
from src.models import lstm_forecast, train_direction_model
from src.sentiment import news_sentiment

st.set_page_config(page_title="AI Stock Analyzer", page_icon="📈", layout="wide")
st.title("📈 AI Stock Market Analysis & Prediction System")
st.caption("Educational project - financial advice nahi hai. Real paise lagane se pehle khud research karein.")

with st.sidebar:
    st.header("Settings")
    ticker = st.text_input("Ticker", "RELIANCE.NS").strip().upper()
    st.caption("NSE: TCS.NS, INFY.NS | BSE: RELIANCE.BO | US: AAPL, TSLA")
    period = st.selectbox("History", ["2y", "5y", "10y"], index=1)
    days = st.slider("Forecast days (LSTM)", 3, 30, 7)
    epochs = st.slider("LSTM epochs", 5, 50, 15)
    run = st.button("Analyze", type="primary")


@st.cache_data(ttl=3600, show_spinner="Data download ho raha hai...")
def get_data(t, p):
    return add_indicators(load_data(t, p))


if not run:
    st.info("Left sidebar me ticker daalein aur **Analyze** dabayein.")
    st.stop()

try:
    df = get_data(ticker, period)
except Exception as e:
    st.error(str(e))
    st.stop()

last, prev = df["Close"].iloc[-1], df["Close"].iloc[-2]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Last Close", f"{last:,.2f}", f"{(last / prev - 1) * 100:.2f}%")
c2.metric("RSI (14)", f"{df['RSI'].iloc[-1]:.1f}")
c3.metric("52w High", f"{df['High'].tail(252).max():,.2f}")
c4.metric("52w Low", f"{df['Low'].tail(252).min():,.2f}")

tab1, tab2, tab3, tab4 = st.tabs(["📊 Technical", "🤖 Prediction", "🧪 Backtest", "📰 Sentiment"])

with tab1:
    d = df.tail(300)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.55, 0.2, 0.25],
                        vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=d.index, open=d.Open, high=d.High, low=d.Low, close=d.Close,
                                 name="Price"), row=1, col=1)
    for col in ["SMA_20", "SMA_50", "BB_upper", "BB_lower"]:
        fig.add_trace(go.Scatter(x=d.index, y=d[col], name=col, line=dict(width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["RSI"], name="RSI"), row=2, col=1)
    fig.add_hline(y=70, line_dash="dot", row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", row=2, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["MACD"], name="MACD"), row=3, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["MACD_signal"], name="Signal"), row=3, col=1)
    fig.update_layout(height=800, xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)

res = train_direction_model(df)

with tab2:
    left, right = st.columns(2)
    with left:
        st.subheader("Next-day direction (Random Forest)")
        p = res["prob_up"]
        st.metric("Probability: price UP kal", f"{p * 100:.1f}%")
        st.write("Signal:", "🟢 BULLISH" if p > 0.55 else "🔴 BEARISH" if p < 0.45 else "🟡 NEUTRAL")
        m = res["metrics"]
        st.write(f"Test accuracy: **{m['accuracy']:.2%}** | Precision: {m['precision']:.2%} "
                 f"| Naive baseline: {m['baseline']:.2%}")
        st.bar_chart(res["importance"])
    with right:
        st.subheader(f"Price forecast - LSTM ({days} days)")
        try:
            with st.spinner("LSTM train ho raha hai..."):
                fc, lm = lstm_forecast(df, days=days, epochs=epochs)
            hist = df["Close"].tail(90)
            f = go.Figure()
            f.add_trace(go.Scatter(x=hist.index, y=hist, name="History"))
            f.add_trace(go.Scatter(x=fc.index, y=fc, name="Forecast", line=dict(dash="dash")))
            st.plotly_chart(f, use_container_width=True)
            st.write(f"Validation RMSE: {lm['rmse']:.2f} | MAPE: {lm['mape']:.2f}%")
            st.dataframe(fc.round(2).to_frame())
        except ImportError as e:
            st.warning(str(e))

with tab3:
    curve, stats = backtest(res["test"])
    st.line_chart(curve)
    cols = st.columns(len(stats))
    for col, (k, v) in zip(cols, stats.items()):
        col.metric(k, f"{v:.2%}" if "return" in k or "drawdown" in k else f"{v:.2f}")
    st.caption("Out-of-sample test period, 0.1% transaction cost. Past performance future ki guarantee nahi.")

with tab4:
    rows, avg = news_sentiment(ticker)
    if avg is None:
        st.write("News/sentiment available nahi (vaderSentiment install karein ya news nahi mili).")
    else:
        st.metric("Average sentiment (-1 to +1)", f"{avg:.2f}")
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
