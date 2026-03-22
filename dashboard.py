import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
from datetime import datetime
import sys
import os
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.streaming.websocket_client import BinanceWebSocket
from src.features.technical import FeatureEngineer
from src.models.setup_model import SetupAwareModel

# Configuración de página
st.set_page_config(
    page_title="Copiloto de Certeza V3",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personalizado
st.markdown("""
<style>
    .big-score {
        font-size: 72px;
        font-weight: bold;
        text-align: center;
        font-family: monospace;
    }
    .signal-card {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        margin: 10px 0;
        transition: all 0.3s ease;
    }
    .signal-green {
        background: linear-gradient(135deg, #1a5a1a, #0a3a0a);
        border: 2px solid #44ff44;
        box-shadow: 0 0 20px rgba(68, 255, 68, 0.3);
    }
    .signal-yellow {
        background: linear-gradient(135deg, #5a5a1a, #3a3a0a);
        border: 2px solid #ffff44;
    }
    .signal-red {
        background: linear-gradient(135deg, #5a1a1a, #3a0a0a);
        border: 2px solid #ff4444;
    }
    .setup-badge {
        display: inline-block;
        padding: 5px 10px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: bold;
    }
    .setup-extreme { background: #ff4444; color: white; }
    .setup-momentum { background: #44ff44; color: black; }
    .setup-pullback { background: #ffaa44; color: black; }
    .setup-breakout { background: #44aaff; color: white; }
    .setup-range { background: #aa44ff; color: white; }
    .metric-card {
        background-color: #1e1e1e;
        padding: 15px;
        border-radius: 10px;
        margin: 5px 0;
    }
    .prob-bar-container {
        background-color: #2a2a2a;
        border-radius: 20px;
        height: 40px;
        margin: 20px 0;
        overflow: hidden;
    }
    .prob-bar {
        height: 100%;
        border-radius: 20px;
        transition: width 0.3s ease;
        display: flex;
        align-items: center;
        justify-content: flex-end;
        padding-right: 15px;
        color: white;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

def load_config():
    with open('config/config.yaml', 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def get_setup_badge(setup_type):
    """Retorna badge HTML para el tipo de setup"""
    badges = {
        'extreme_long': '<span class="setup-badge setup-extreme">🔥 EXTREME LONG</span>',
        'extreme_short': '<span class="setup-badge setup-extreme">🔥 EXTREME SHORT</span>',
        'momentum_long': '<span class="setup-badge setup-momentum">📈 MOMENTUM LONG</span>',
        'momentum_short': '<span class="setup-badge setup-momentum">📉 MOMENTUM SHORT</span>',
        'pullback_long': '<span class="setup-badge setup-pullback">🔄 PULLBACK LONG</span>',
        'pullback_short': '<span class="setup-badge setup-pullback">🔄 PULLBACK SHORT</span>',
        'breakout_long': '<span class="setup-badge setup-breakout">🚀 BREAKOUT LONG</span>',
        'breakout_short': '<span class="setup-badge setup-breakout">📉 BREAKOUT SHORT</span>',
        'range_long': '<span class="setup-badge setup-range">📊 RANGE LONG</span>',
        'range_short': '<span class="setup-badge setup-range">📊 RANGE SHORT</span>'
    }
    return badges.get(setup_type, '<span class="setup-badge">⏳ ESPERAR</span>')

def create_gauge(prob, color):
    """Crea medidor visual"""
    return f"""
    <div class="prob-bar-container">
        <div class="prob-bar" style="width: {prob*100}%; background-color: {color};">
            {prob*100:.1f}%
        </div>
    </div>
    """

@st.cache_resource
def load_model():
    config = load_config()
    model = SetupAwareModel(config)
    try:
        model.load('models/setup_aware_model.pkl')
        with open('models/feature_names.txt', 'r', encoding='utf-8') as f:
            feature_names = [line.strip() for line in f.readlines()]
        model.feature_names = feature_names
        return model
    except Exception as e:
        st.error(f"⚠️ Error cargando modelo: {e}")
        st.info("Ejecuta 'python train.py' primero para entrenar el modelo.")
        st.stop()

@st.cache_resource
def init_websocket():
    config = load_config()
    symbols = config['data']['symbols']
    ws = BinanceWebSocket(symbols=symbols, timeframe="1m")
    ws.start()
    return ws

def main():
    st.title("🎯 Copiloto de Certeza V3")
    st.caption("Multi-Setup Model | Extreme | Momentum | Pullback | Breakout | Range")
    
    # Cargar recursos
    model = load_model()
    ws = init_websocket()
    config = load_config()
    feature_engineer = FeatureEngineer(config['features'])
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuración")
        symbols = config['data']['symbols']
        selected_symbol = st.selectbox("Símbolo", symbols)
        
        st.divider()
        st.header("📊 Setups Activos")
        for setup in config['setups']:
            if config['setups'][setup]['enabled']:
                st.success(f"✅ {setup.upper()}")
        
        st.divider()
        st.header("🎯 Interpretación")
        st.markdown("""
        | Confianza | Señal | Acción |
        |-----------|-------|--------|
        | > 85% | 🟢 FUERTE | EJECUTAR |
        | 70-85% | 🟡 MODERADA | Ejecutar con SL |
        | 60-70% | 🟠 DUDOSA | Esperar confirmación |
        | < 60% | 🔴 DÉBIL | NO OPERAR |
        """)
        
        st.divider()
        st.header("📈 Latencia")
        latency_placeholder = st.empty()
    
    # Obtener datos
    df = ws.get_dataframe(selected_symbol)
    
    if df.empty or len(df) < 30:
        st.warning(f"⏳ Conectando a WebSocket... Velas: {len(df)}/30")
        
        # Mostrar latencia
        latency_stats = ws.get_latency_stats()
        latency_placeholder.metric(
            "Latencia Promedio",
            f"{latency_stats.get('avg_ms', 0):.0f} ms",
            delta="✅ Bueno" if latency_stats.get('avg_ms', 500) < 200 else "⚠️ Alta"
        )
        
        time.sleep(2)
        st.rerun()
        st.stop()
    
    # Calcular features
    try:
        df_features = feature_engineer.create_all_features(df)
        
        if len(df_features) < 10:
            st.warning("Calculando indicadores...")
            time.sleep(1)
            st.rerun()
            st.stop()
        
        # Último dato
        latest = df_features.iloc[-1]
        current_price = latest['close']
        
        # Preparar features
        feature_values = {}
        for feat in model.feature_names:
            feature_values[feat] = latest[feat] if feat in latest.index else 0.0
        
        X_pred = pd.DataFrame([feature_values])
        
        # Predecir
        prediction = model.predict(X_pred)
        
        # Configurar colores
        if prediction['signal_color'] == 'green':
            signal_class = "signal-green"
            bar_color = "#44ff44"
        elif prediction['signal_color'] == 'yellow':
            signal_class = "signal-yellow"
            bar_color = "#ffff44"
        else:
            signal_class = "signal-red"
            bar_color = "#ff4444"
        
        # Dashboard principal
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown(f'<div class="signal-card {signal_class}">', unsafe_allow_html=True)
            st.markdown(f'<div class="big-score">{prediction["confidence"]*100:.1f}%</div>', unsafe_allow_html=True)
            st.markdown(f"<h3>{prediction['direction']} - {prediction['setup_suggestion']}</h3>", unsafe_allow_html=True)
            st.markdown(f"<p style='font-size:18px'><strong>Confianza: {prediction['signal_strength'].upper()}</strong></p>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
            st.markdown(create_gauge(prediction['confidence'], bar_color), unsafe_allow_html=True)
        
        with col2:
            st.metric("💰 Precio", f"${current_price:,.2f}")
            st.metric("📉 RSI", f"{latest.get('rsi', 0):.1f}")
            
            rsi_val = latest.get('rsi', 100)
            if rsi_val < 15:
                st.error(f"🔥 RSI EXTREMO: {rsi_val:.1f} - CAPITULACIÓN")
            elif rsi_val > 85:
                st.warning(f"⚠️ RSI EXTREMO: {rsi_val:.1f} - SOBRECOMPRA")
            elif rsi_val < 30:
                st.info(f"📉 RSI OVERSOLD: {rsi_val:.1f}")
            elif rsi_val > 70:
                st.info(f"📈 RSI OVERBOUGHT: {rsi_val:.1f}")
        
        # Probabilidades LONG/SHORT
        st.divider()
        st.subheader("🎯 Probabilidades por Dirección")
        
        col_prob1, col_prob2 = st.columns(2)
        
        with col_prob1:
            long_color = "#44ff44" if prediction['long_probability'] > 0.6 else "#888888"
            st.markdown(f"""
            <div style="text-align:center; padding:20px;">
                <h2>🟢 LONG</h2>
                <div style="font-size:48px; color:{long_color};">{prediction['long_probability']*100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col_prob2:
            short_color = "#ff4444" if prediction['short_probability'] > 0.6 else "#888888"
            st.markdown(f"""
            <div style="text-align:center; padding:20px;">
                <h2>🔴 SHORT</h2>
                <div style="font-size:48px; color:{short_color};">{prediction['short_probability']*100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Features clave
        st.divider()
        st.subheader("🎯 Señales de Entrada")
        
        col_s1, col_s2, col_s3, col_s4 = st.columns(4)
        
        with col_s1:
            rsi_extreme = latest.get('rsi_extreme_low', 0)
            st.metric("🔥 RSI < 15", "✅ ACTIVO" if rsi_extreme else "❌ INACTIVO")
        
        with col_s2:
            ema_cross = latest.get('ema_cross_up', 0)
            st.metric("🔄 Cruce EMA 9/21", "✅ ALCISTA" if ema_cross else "SIN CRUCE")
        
        with col_s3:
            volume_panic = latest.get('volume_panic', 0)
            st.metric("📊 Volumen Pánico", "✅ SÍ" if volume_panic else "NO")
        
        with col_s4:
            bb_breakout = latest.get('breakout_upper', 0)
            st.metric("🚀 Breakout", "✅ SÍ" if bb_breakout else "NO")
        
        # Gráfico técnico
        st.divider()
        st.subheader("📈 Análisis Técnico en Tiempo Real")
        
        last_candles = df.tail(100)
        
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                           vertical_spacing=0.05,
                           row_heights=[0.5, 0.25, 0.25])
        
        # Candlestick
        fig.add_trace(go.Candlestick(
            x=last_candles.index,
            open=last_candles['open'],
            high=last_candles['high'],
            low=last_candles['low'],
            close=last_candles['close'],
            name='Precio'
        ), row=1, col=1)
        
        # EMAs
        for period, color in [(9, 'cyan'), (21, 'yellow'), (50, 'orange'), (200, 'red')]:
            ema_col = f'ema_{period}'
            if ema_col in last_candles.columns:
                fig.add_trace(go.Scatter(
                    x=last_candles.index,
                    y=last_candles[ema_col],
                    name=f'EMA {period}',
                    line=dict(width=1.5, color=color)
                ), row=1, col=1)
        
        # Bollinger Bands
        if 'bb_upper' in last_candles.columns:
            fig.add_trace(go.Scatter(
                x=last_candles.index,
                y=last_candles['bb_upper'],
                name='BB Upper',
                line=dict(width=1, color='gray', dash='dash')
            ), row=1, col=1)
            fig.add_trace(go.Scatter(
                x=last_candles.index,
                y=last_candles['bb_lower'],
                name='BB Lower',
                line=dict(width=1, color='gray', dash='dash'),
                fill='tonexty'
            ), row=1, col=1)
        
        # RSI
        if 'rsi' in last_candles.columns:
            fig.add_trace(go.Scatter(
                x=last_candles.index,
                y=last_candles['rsi'],
                name='RSI',
                line=dict(color='purple', width=2)
            ), row=2, col=1)
            fig.add_hline(y=15, line_dash="dash", line_color="red", row=2, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="orange", row=2, col=1)
            fig.add_hline(y=70, line_dash="dash", line_color="orange", row=2, col=1)
            fig.add_hline(y=85, line_dash="dash", line_color="red", row=2, col=1)
        
        # Volumen
        if 'volume_zscore' in last_candles.columns:
            colors = ['red' if z > 2 else 'orange' if z > 1 else 'gray' 
                     for z in last_candles['volume_zscore']]
            fig.add_trace(go.Bar(
                x=last_candles.index,
                y=last_candles['volume'],
                name='Volumen',
                marker_color=colors
            ), row=3, col=1)
        
        fig.update_layout(height=800, title=f"{selected_symbol} - Análisis Técnico")
        fig.update_xaxes(title_text="Fecha", row=3, col=1)
        st.plotly_chart(fig, use_container_width=True)
        
        # Evolución del score
        st.divider()
        st.subheader("📈 Evolución del Score de Probabilidad")
        
        # Calcular scores históricos
        scores = []
        score_dates = []
        n_candles = min(50, len(df_features))
        
        for i in range(n_candles):
            try:
                row_idx = -(n_candles - i)
                if abs(row_idx) <= len(df_features):
                    row = df_features.iloc[row_idx]
                    fvals = {feat: row[feat] if feat in row.index else 0.0 
                            for feat in model.feature_names}
                    X_row = pd.DataFrame([fvals])
                    pred = model.predict(X_row)
                    scores.append(pred['confidence'])
                    score_dates.append(row.name)
            except:
                scores.append(0)
                if len(df_features) > i:
                    score_dates.append(df_features.index[-(n_candles - i)])
        
        if scores:
            scores_series = pd.Series(scores, index=score_dates[-len(scores):])
            
            fig_scores = go.Figure()
            fig_scores.add_trace(go.Scatter(
                x=scores_series.index,
                y=scores_series * 100,
                mode='lines+markers',
                name='Confianza',
                line=dict(color='cyan', width=3),
                fill='tozeroy',
                fillcolor='rgba(0, 255, 255, 0.2)',
                marker=dict(size=8, color=scores_series * 100,
                           colorscale='RdYlGn', showscale=True)
            ))
            
            fig_scores.add_hrect(y0=85, y1=100, line_width=0, fillcolor="green", opacity=0.2)
            fig_scores.add_hrect(y0=70, y1=85, line_width=0, fillcolor="yellow", opacity=0.2)
            fig_scores.add_hrect(y0=60, y1=70, line_width=0, fillcolor="orange", opacity=0.2)
            fig_scores.add_hrect(y0=0, y1=60, line_width=0, fillcolor="red", opacity=0.2)
            
            fig_scores.update_layout(
                title="Evolución de la Confianza (últimas 50 velas)",
                yaxis_title="Confianza (%)",
                xaxis_title="Tiempo",
                height=400
            )
            st.plotly_chart(fig_scores, use_container_width=True)
        
        # Mostrar latencia
        latency_stats = ws.get_latency_stats()
        latency_placeholder.metric(
            "Latencia Promedio",
            f"{latency_stats.get('avg_ms', 0):.0f} ms",
            delta="Excelente" if latency_stats.get('avg_ms', 500) < 200 else "Aceptable"
        )
        
        # Auto-refresh
        time.sleep(3)
        st.rerun()
        
    except Exception as e:
        st.error(f"Error: {e}")
        import traceback
        st.code(traceback.format_exc())
        st.info("Reconectando...")
        time.sleep(2)
        st.rerun()

if __name__ == "__main__":
    main()