
import streamlit as st
import cv2
import numpy as np
from pathlib import Path
import sys
import plotly.graph_objects as go
from collections import deque

# Add Backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from Backend.detector import initialize_detector, predict_violence, reset_smoothing, get_model_info
from Backend.video_processing import process_video
from Backend.sms_alert import initialize_sms, send_sms, should_send_alert


def initialize_session_state():
    if 'detector' not in st.session_state:
        st.session_state.detector = None
    
    if 'sms_manager' not in st.session_state:
        st.session_state.sms_manager = initialize_sms()
    
    if 'alert_sent' not in st.session_state:
        st.session_state.alert_sent = False
    
    if 'previous_score' not in st.session_state:
        st.session_state.previous_score = 0.0
    
    if 'violence_scores' not in st.session_state:
        st.session_state.violence_scores = deque(maxlen=50)
    
    if 'frame_indices' not in st.session_state:
        st.session_state.frame_indices = deque(maxlen=50)
    
    if 'graph_figure' not in st.session_state:
        st.session_state.graph_figure = None


def create_score_plot(frame_indices, scores):

    fig = go.Figure()
    
    # Add main score trace
    fig.add_trace(go.Scatter(
        x=list(frame_indices),
        y=list(scores),
        mode='lines+markers',
        name='Violence Score',
        line=dict(color='rgb(31, 119, 180)', width=2),
        marker=dict(size=6),
        hovertemplate='<b>Frame %{x}</b><br>Score: %{y:.4f}<extra></extra>'
    ))
    
    # Add detection threshold line at y=0.75
    fig.add_hline(
        y=0.75,
        line_dash="dash",
        line_color="red",
        line_width=2,
        annotation_text="Detection Threshold (0.75)",
        annotation_position="right"
    )
    
    fig.update_layout(
        title="Violence Detection Score Over Time (Last 50 Predictions)",
        xaxis_title="Frame Index",
        yaxis_title="Violence Score (0-1)",
        hovermode='x unified',
        height=400,
        template="plotly_white",
        yaxis=dict(range=[0, 1]),
        xaxis=dict(autorange=True),
        showlegend=True,
        legend=dict(x=0.01, y=0.99)
    )
    
    return fig


def update_score_plot(fig, frame_indices, scores):

    if fig is None:
        return create_score_plot(frame_indices, scores)
    
    # Update the trace data (much faster than recreating)
    fig.data[0].x = list(frame_indices)
    fig.data[0].y = list(scores)
    
    return fig


def ensure_detector_initialized(detection_mode):

    if st.session_state.detector is None:
        # Initialize detector - always uses 224×224 (model requirement)
        st.session_state.detector = initialize_detector()
        
        if detection_mode == "Real-Time Mode":
            st.info(f"🔄 Detector initialized (Real-Time: frame_skip=3, 224×224 resolution)")
        else:
            st.info(f"🔄 Detector initialized (High Accuracy: frame_skip=1, 224×224 resolution)")


def main():
    st.set_page_config(page_title="Violence Detection", layout="wide")
    
    # Initialize session state
    initialize_session_state()
    
    # Header
    st.markdown("<h1 style='text-align: center;'>🚨 Real-time Violence Detection</h1>", unsafe_allow_html=True)
    st.markdown("")
    st.markdown("")
    st.markdown("")
    
    # Set default values
    detection_mode = "Real-Time Mode"
    frame_skip = 3
    threshold = 0.75
    playback_speed = 1.0
    phone_number = ""
    
    # Main content area - wider left for video, narrower right for camera
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📹 Video Upload")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Choose a video file",
            type=['mp4', 'avi', 'mov', 'mkv']
        )
        
        if uploaded_file is not None:
            # Save uploaded file temporarily
            video_path = Path("temp_video.mp4")
            with open(video_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            st.success(f"✓ Video uploaded: {uploaded_file.name}")
            
            # Process video
            if st.button("🚀 Start Detection", key="process_video"):
                st.session_state.violence_scores.clear()
                st.session_state.frame_indices.clear()
                st.session_state.alert_sent = False
                st.session_state.detector = None  # Reset detector for re-initialization with new resolution
                st.session_state.graph_figure = None
                
                # Ensure detector is initialized with appropriate resolution based on mode
                ensure_detector_initialized(detection_mode)
                
                # Reset score smoothing for new video
                reset_smoothing()
                
                # Placeholders for dynamic updates
                frame_placeholder = st.empty()
                score_placeholder = st.empty()
                fps_placeholder = st.empty()
                status_placeholder = st.empty()
                progress_placeholder = st.empty()
                alert_placeholder = st.empty()
                graph_placeholder = st.empty()
                stats_placeholder = st.empty()
                
                violence_count = 0
                frame_count_display = 0
                
                try:
                    # Pass playback speed and detection mode to synchronize video playback
                    for frame, score, frame_index, fps in process_video(
                        str(video_path), 
                        predict_violence, 
                        frame_skip=frame_skip,
                        playback_speed=playback_speed
                    ):
                        
                        # Atomic update: score tracking + frame display synchronized
                        st.session_state.violence_scores.append(score)
                        st.session_state.frame_indices.append(frame_index)
                        frame_count_display += 1
                        
                        # Prepare display frame (non-blocking)
                        display_frame = frame.copy()
                        
                        # Add score overlay with synchronized information including FPS
                        text = f"Score: {score:.4f} | Frame: {frame_index} | FPS: {fps:.1f}"
                        color = (0, 0, 255) if score > threshold else (0, 255, 0)
                        cv2.putText(display_frame, text, (10, 30),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                        
                        # Convert BGR to RGB for display
                        display_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                        
                        # Update UI elements efficiently
                        frame_placeholder.image(display_frame, use_column_width=True)
                        
                        # Display status indicator based on score
                        if score > threshold:
                            status_placeholder.error(
                                f"🔴 **ALERT** - Score: {score:.4f} | Threshold: {threshold}",
                                icon="🚨"
                            )
                        else:
                            status_placeholder.success(
                                f"🟢 **NORMAL** - Score: {score:.4f} | Threshold: {threshold}",
                                icon="✅"
                            )
                        
                        # Update score metric (lightweight update)
                        score_color = "🔴" if score > threshold else "🟢"
                        score_placeholder.metric(
                            "Current Violence Score",
                            f"{score:.4f}",
                            delta=f"{score_color} {'ALERT' if score > threshold else 'Normal'}"
                        )
                        
                        # Update FPS metric (lightweight update)
                        fps_placeholder.metric(
                            "Processing FPS",
                            f"{fps:.1f}",
                            delta=f"Mode: {detection_mode.split()[0]}"
                        )
                        
                        # Check for violence
                        if score > threshold:
                            violence_count += 1
                            alert_placeholder.warning(
                                f"⚠️ **VIOLENCE DETECTED** - Frame {frame_index}",
                                icon="⚠️"
                            )
                            
                            # Send SMS alert only when threshold is crossed from below
                            if should_send_alert(score, threshold) and phone_number:
                                send_sms(phone_number, f"⚠ Violence detected at frame {frame_index} (score: {score:.4f})")
                                st.session_state.alert_sent = True
                                alert_placeholder.success(f"📱 SMS sent to {phone_number}")
                        else:
                            alert_placeholder.empty()
                        
                        # Update progress with synchronized info including FPS
                        progress_placeholder.progress(
                            min(frame_count_display / 50, 1.0),
                            text=f"Prediction {frame_count_display}/50 (FPS: {fps:.1f} | Speed: {playback_speed}x)"
                        )
                        
                        # Update graph efficiently (every 4 frames to reduce UI overhead)
                        # Score reuse optimization yields more frames between predictions
                        if frame_count_display % 4 == 0:
                            st.session_state.graph_figure = update_score_plot(
                                st.session_state.graph_figure,
                                st.session_state.frame_indices,
                                st.session_state.violence_scores
                            )
                            graph_placeholder.plotly_chart(
                                st.session_state.graph_figure, 
                                use_container_width=True
                            )
                    
                    # Final graph update
                    if st.session_state.graph_figure is not None:
                        st.session_state.graph_figure = update_score_plot(
                            st.session_state.graph_figure,
                            st.session_state.frame_indices,
                            st.session_state.violence_scores
                        )
                        graph_placeholder.plotly_chart(st.session_state.graph_figure, use_container_width=True)
                    
                    # Final statistics
                    total_scores = len(st.session_state.violence_scores)
                    violence_percentage = (violence_count / total_scores * 100) if total_scores > 0 else 0
                    
                    # Final status indicator
                    if violence_count > 0:
                        status_placeholder.error(
                            f"🔴 **FINAL STATUS: ALERT** - Violence detected in {violence_count} prediction(s)",
                            icon="🚨"
                        )
                    else:
                        status_placeholder.success(
                            f"🟢 **FINAL STATUS: NORMAL** - No violence detected in any predictions",
                            icon="✅"
                        )
                    
                    stats_placeholder.markdown(f"""
                    ### 📊 Detection Summary (Last 50 Predictions)
                    - **Predictions Made**: {total_scores}
                    - **Violence Detections**: {violence_count}
                    - **Detection Rate**: {violence_percentage:.2f}%
                    - **Max Score**: {max(st.session_state.violence_scores) if st.session_state.violence_scores else 0:.4f}
                    - **Avg Score**: {np.mean(list(st.session_state.violence_scores)) if st.session_state.violence_scores else 0:.4f}
                    - **Threshold**: {threshold}
                    """)
                    
                    st.success("✅ Video processing completed!")
                    
                except Exception as e:
                    st.error(f"❌ Error processing video: {e}")
                    import traceback
                    st.error(traceback.format_exc())
                
                finally:
                    # Cleanup
                    if video_path.exists():
                        video_path.unlink()
    
    with col2:
        st.subheader("📷 Camera Feed")
        
        if st.button("📹 Access Camera", key="camera_button"):
            st.session_state.camera_active = True
        
        if 'camera_active' in st.session_state and st.session_state.camera_active:
            st.info("📹 Camera access started - Check your system for camera permission request")
            st.write("Camera feed would appear here...")
            
            if st.button("Stop Camera", key="stop_camera"):
                st.session_state.camera_active = False
                st.rerun()


if __name__ == "__main__":
    main()