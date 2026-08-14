import librosa
import numpy as np
import json
import base64
import os
import tempfile
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import soundfile as sf
from flask import Flask, request, jsonify, send_from_directory
import os

app = Flask(__name__, static_folder='.', static_url_path='')

@app.route('/')
def index():
    """返回游戏页面"""
    return send_from_directory('.', 'index.html')

# 确保其他静态文件也能被访问
@app.route('/<path:filename>')
def static_files(filename):
    return send_from_directory('.', filename)

CORS(app)


class WindChartGenerator:
    def __init__(self, audio_path, sr=22050):
        self.y, self.sr = librosa.load(audio_path, sr=sr, mono=True)
        self.hop_length = 512

    def _to_python_type(self, value):
        """将 numpy 类型转换为 Python 原生类型"""
        if isinstance(value, (np.int8, np.int16, np.int32, np.int64)):
            return int(value)
        elif isinstance(value, (np.float16, np.float32, np.float64)):
            return float(value)
        elif isinstance(value, np.ndarray):
            return value.tolist()
        elif isinstance(value, (list, tuple)):
            return [self._to_python_type(item) for item in value]
        elif isinstance(value, dict):
            return {key: self._to_python_type(val) for key, val in value.items()}
        else:
            return value

    def generate(self):
        # 1. RMS 能量
        rms = librosa.feature.rms(y=self.y, hop_length=self.hop_length)[0]
        rms_times = librosa.times_like(rms, sr=self.sr, hop_length=self.hop_length)

        # 2. Onset 检测
        onset_env = librosa.onset.onset_strength(
            y=self.y, sr=self.sr, hop_length=self.hop_length
        )
        onset_frames = librosa.onset.onset_detect(
            onset_envelope=onset_env,
            sr=self.sr,
            hop_length=self.hop_length
        )
        onset_times = librosa.frames_to_time(
            onset_frames, sr=self.sr, hop_length=self.hop_length
        )

        # 3. BPM 检测
        tempo, beat_frames = librosa.beat.beat_track(
            y=self.y, sr=self.sr, hop_length=self.hop_length
        )
        beat_times = librosa.frames_to_time(
            beat_frames, sr=self.sr, hop_length=self.hop_length
        )

        # 4. 生成风事件
        wind_events = []
        directions = [[0, -1], [0, 1], [-1, 0], [1, 0]]

        rms_normalized = (rms - rms.min()) / (rms.max() - rms.min() + 0.001)

        # 获取能量阈值（动态调整）
        threshold = np.percentile(rms_normalized, 60)

        for i, onset in enumerate(onset_times):
            idx = min(np.argmin(np.abs(rms_times - onset)), len(rms) - 1)
            energy = rms_normalized[idx]

            # 能量高于阈值才触发
            if energy > threshold:
                # 能量越高持续越久，速度越快
                duration = 0.15 + energy * 3.0
                speed_boost = 1.0 + energy * 2.5

                # 方向：按节拍循环
                beat_idx = int(onset / (60 / tempo)) if tempo > 0 else i
                dir_idx = beat_idx % 4

                wind_events.append({
                    "time": float(onset),  # 转换为 Python float
                    "direction": directions[dir_idx],
                    "duration": round(min(float(duration), 4.0), 2),  # 转换为 Python float
                    "speed_multiplier": round(min(float(speed_boost), 3.0), 2),  # 转换为 Python float
                    "energy": float(energy)  # 转换为 Python float
                })

        # 按时间排序
        wind_events.sort(key=lambda x: x["time"])

        # 合并太近的事件
        merged = []
        for e in wind_events:
            if merged and e["time"] - merged[-1]["time"] < 0.12:
                if e["energy"] > merged[-1]["energy"]:
                    merged[-1] = e
            else:
                merged.append(e)

        # 转换所有值为 Python 原生类型
        result = {
            "bpm": float(tempo) if tempo > 0 else 120.0,  # 转换为 Python float
            "duration": round(float(len(self.y) / self.sr), 1),  # 转换为 Python float
            "total_events": len(merged),  # 已经是 int
            "wind_events": merged
        }

        # 使用递归转换确保所有值都是 JSON 可序列化的
        return self._to_python_type(result)

class DualFluxGenerator:
    def __init__(self, audio_path, sr=22050):
        self.y, self.sr = librosa.load(audio_path, sr=sr, mono=True)
        self.hop_length = 512

    def analyze(self):
        # 1. HPSS 分离
        y_harmonic, y_percussive = librosa.effects.hpss(self.y)

        # 2. 分别计算频谱通量
        # 谐波通量 (旋律变化)
        harmonic_stft = librosa.stft(y_harmonic, hop_length=self.hop_length)
        harmonic_flux = librosa.onset.onset_strength(
            S=np.abs(harmonic_stft),
            sr=self.sr,
            hop_length=self.hop_length
        )

        # 打击乐通量 (节奏变化)
        percussive_stft = librosa.stft(y_percussive, hop_length=self.hop_length)
        percussive_flux = librosa.onset.onset_strength(
            S=np.abs(percussive_stft),
            sr=self.sr,
            hop_length=self.hop_length
        )

        # 3. 归一化
        harmonic_flux_norm = (harmonic_flux - harmonic_flux.min()) / (harmonic_flux.max() - harmonic_flux.min() + 0.001)
        percussive_flux_norm = (percussive_flux - percussive_flux.min()) / (
                    percussive_flux.max() - percussive_flux.min() + 0.001)

        # 4. 生成时间轴
        times = librosa.times_like(harmonic_flux, sr=self.sr, hop_length=self.hop_length)

        return {
            'times': times.tolist(),
            'harmonic_flux': harmonic_flux_norm.tolist(),
            'percussive_flux': percussive_flux_norm.tolist()
        }

    def generate_chart(self):
        features = self.analyze()

        # 采样间隔 (每 0.1 秒) - 保持较密的采样点
        sample_rate = int(0.3 / (self.hop_length / self.sr))

        chart = {
            'harmonic_spawn_configs': [],
            'percussive_spawn_configs': []
        }

        for i in range(0, len(features['times']), max(1, sample_rate)):
            if i >= len(features['times']):
                break

            time = features['times'][i]
            harmonic_val = features['harmonic_flux'][i] if i < len(features['harmonic_flux']) else 0.1
            percussive_val = features['percussive_flux'][i] if i < len(features['percussive_flux']) else 0.1

            # 只保存 flux 值，不计算 count（由前端实时映射）
            chart['harmonic_spawn_configs'].append({
                'time': round(time, 2),
                'flux': round(min(max(harmonic_val, 0), 1), 3),  # 限制 0~1
                'cooldown': max(2, 8 - harmonic_val * 6)
            })

            chart['percussive_spawn_configs'].append({
                'time': round(time, 2),
                'flux': round(min(max(percussive_val, 0), 1), 3),  # 限制 0~1
                'cooldown': max(2, 8 - percussive_val * 6)
            })

        return chart

import subprocess
import tempfile

def fast_load_mp3(path, sr=22050):
    """用 ffmpeg 快速解码为 numpy 数组"""
    cmd = [
        'ffmpeg', '-i', path, 
        '-ar', str(sr), '-ac', '1', 
        '-f', 'f32le', '-'
    ]
    result = subprocess.run(cmd, capture_output=True)
    audio = np.frombuffer(result.stdout, dtype=np.float32)
    return audio, sr

@app.route('/api/analyze', methods=['POST'])
def analyze_audio():
    try:
        if 'audio' not in request.files:
            return jsonify({'error': '没有上传音频文件'}), 400

        file = request.files['audio']
        if file.filename == '':
            return jsonify({'error': '文件名为空'}), 400

        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as tmp:
            file.save(tmp.name)
            tmp_path = tmp.name

        try:
            # 1. 生成风事件 (原有)
            y, sr =  fast_load_mp3(tmp_path, sr=22050)

            # 两个生成器共用同一份数据
            wind_generator = WindChartGenerator.__new__(WindChartGenerator)
            wind_generator.y, wind_generator.sr = y, sr
            wind_generator.hop_length = 512
            chart = wind_generator.generate()

            flux_generator = DualFluxGenerator.__new__(DualFluxGenerator)
            flux_generator.y, flux_generator.sr = y, sr
            flux_generator.hop_length = 512
            flux_chart = flux_generator.generate_chart()

            # 合并到 chart
            chart['harmonic_spawn_configs'] = flux_chart['harmonic_spawn_configs']
            chart['percussive_spawn_configs'] = flux_chart['percussive_spawn_configs']

            # 读取音频并转 base64
            with open(tmp_path, 'rb') as f:
                audio_base64 = base64.b64encode(f.read()).decode('utf-8')

            return jsonify({
                'success': True,
                'chart': chart,
                'audio_base64': audio_base64,
                'filename': file.filename
            })

        finally:
            try:
                os.unlink(tmp_path)
            except:
                pass

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})




if __name__ == '__main__':
    print("🎵 律动风行者 - 音频分析服务启动")
    print("📍 http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)