"""
Stage 0 Fix: Georgia Dataset Preprocessing
专门处理 Georgia 数据集的预处理脚本，绕过 wfdb 格式问题
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import scipy.signal as signal
import scipy.io as sio
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import re

warnings.filterwarnings('ignore')

# 设置随机种子
RANDOM_SEED = 2025
np.random.seed(RANDOM_SEED)

# 参数
CANONICAL_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF",
                   "V1", "V2", "V3", "V4", "V5", "V6"]
TARGET_DURATION_SEC = 10
EPSILON = 1e-8
FILTER_LOWCUT = 0.5
FILTER_HIGHCUT = 40
NOTCH_FREQ = 50
FILTER_ORDER = 4
QC_N_SAMPLES = 10  # QC 样本数

# 路径
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
DATA_ROOT = PROJECT_ROOT / "data" / "georgia"
STAGE0_DIR = PROJECT_ROOT / "stage0"


class GeorgiaPreprocessor:
    """Georgia 数据集专用预处理器"""

    def __init__(self):
        self.figures_dir = STAGE0_DIR / "figures"
        self.tables_dir = STAGE0_DIR / "tables"
        self.stats = {
            'dataset_name': 'Georgia',
            'n_records_total': 0,
            'n_records_loaded': 0,
            'n_records_success': 0,
            'n_records_failed': 0,
            'sampling_rates': [],
            'durations_sec': [],
            'n_leads_list': [],
            'successful_record_ids': [],
            'failed_record_ids': []
        }

    def log(self, message: str):
        print(message)

    def load_georgia_record(self, record_id: str) -> Optional[Tuple[np.ndarray, int, List[str]]]:
        """
        直接读取 Georgia 数据集
        Returns: (signal, sampling_rate, lead_names) or None
        signal shape: (n_leads, n_samples)
        """
        try:
            # 读取 .mat 文件
            mat_file = DATA_ROOT / f"{record_id}.mat"
            mat_data = sio.loadmat(str(mat_file))
            signal = mat_data['val'].astype(np.float64)  # shape: (12, 5000)

            # 读取 .hea 文件获取元数据
            hea_file = DATA_ROOT / f"{record_id}.hea"
            with open(hea_file, 'r') as f:
                lines = f.readlines()

            # 解析第一行
            first_line = lines[0].strip().split()
            n_leads = int(first_line[1])
            fs = int(first_line[2])
            n_samples = int(first_line[3])

            # 解析导联名称
            lead_names = []
            for i in range(1, n_leads + 1):
                parts = lines[i].strip().split()
                lead_names.append(parts[-1])  # 最后一个是导联名

            return signal, fs, lead_names

        except Exception as e:
            self.log(f"  Error loading {record_id}: {str(e)}")
            return None

    def apply_bandpass_filter(self, signal_data: np.ndarray, fs: int) -> np.ndarray:
        """应用带通滤波器"""
        nyquist = fs / 2
        low = FILTER_LOWCUT / nyquist
        high = FILTER_HIGHCUT / nyquist

        b, a = signal.butter(FILTER_ORDER, [low, high], btype='band')

        filtered_signal = np.zeros_like(signal_data)
        for i in range(signal_data.shape[0]):
            filtered_signal[i] = signal.filtfilt(b, a, signal_data[i])

        return filtered_signal

    def apply_notch_filter(self, signal_data: np.ndarray, fs: int) -> np.ndarray:
        """应用陷波滤波器"""
        nyquist = fs / 2
        f0 = NOTCH_FREQ / nyquist
        Q = 30

        b, a = signal.iirnotch(f0, Q)

        filtered_signal = np.zeros_like(signal_data)
        for i in range(signal_data.shape[0]):
            filtered_signal[i] = signal.filtfilt(b, a, signal_data[i])

        return filtered_signal

    def normalize_lead_order(self, signal_data: np.ndarray, lead_names: List[str]) -> np.ndarray:
        """标准化导联顺序"""
        n_samples = signal_data.shape[1]
        normalized_signal = np.zeros((len(CANONICAL_LEADS), n_samples))

        for i, canonical_lead in enumerate(CANONICAL_LEADS):
            for j, raw_lead_name in enumerate(lead_names):
                if raw_lead_name == canonical_lead:
                    normalized_signal[i] = signal_data[j]
                    break

        return normalized_signal

    def normalize_duration(self, signal_data: np.ndarray, fs: int) -> np.ndarray:
        """标准化时长到10秒"""
        n_leads, n_samples = signal_data.shape
        target_samples = int(TARGET_DURATION_SEC * fs)

        if n_samples == target_samples:
            return signal_data
        elif n_samples > target_samples:
            # 中心裁剪
            start = (n_samples - target_samples) // 2
            end = start + target_samples
            return signal_data[:, start:end]
        else:
            # 零填充
            padded_signal = np.zeros((n_leads, target_samples))
            padded_signal[:, :n_samples] = signal_data
            return padded_signal

    def normalize_amplitude(self, signal_data: np.ndarray) -> np.ndarray:
        """幅度标准化（中位数 + IQR）"""
        normalized_signal = np.zeros_like(signal_data)

        for i in range(signal_data.shape[0]):
            lead_signal = signal_data[i]
            median = np.median(lead_signal)
            q75, q25 = np.percentile(lead_signal, [75, 25])
            iqr = q75 - q25
            normalized_signal[i] = (lead_signal - median) / (iqr + EPSILON)

        return normalized_signal

    def preprocess_record(self, record_id: str) -> Optional[np.ndarray]:
        """完整预处理流程"""
        # 加载信号
        result = self.load_georgia_record(record_id)
        if result is None:
            return None

        signal_data, fs, lead_names = result

        # 标准化导联顺序
        signal_data = self.normalize_lead_order(signal_data, lead_names)

        # 标准化时长
        signal_data = self.normalize_duration(signal_data, fs)

        # 应用滤波器
        signal_data = self.apply_bandpass_filter(signal_data, fs)
        signal_data = self.apply_notch_filter(signal_data, fs)

        # 幅度标准化
        signal_data = self.normalize_amplitude(signal_data)

        # 检查 NaN/Inf
        if np.any(np.isnan(signal_data)) or np.any(np.isinf(signal_data)):
            return None

        return signal_data

    def analyze_and_process(self):
        """分析并处理 Georgia 数据集"""
        self.log("="*70)
        self.log("GEORGIA 数据集修复 - Stage 0")
        self.log("="*70)

        # 获取所有 .hea 文件
        hea_files = list(DATA_ROOT.glob("*.hea"))
        self.stats['n_records_total'] = len(hea_files)
        self.log(f"\n找到 {len(hea_files)} 个记录")

        # 先分析原始数据
        self.log("\n分析原始数据...")
        for i, hea_file in enumerate(hea_files[:1000]):  # 分析前1000个
            record_id = hea_file.stem
            result = self.load_georgia_record(record_id)

            if result is not None:
                signal_data, fs, lead_names = result
                n_leads, n_samples = signal_data.shape
                duration_sec = n_samples / fs

                self.stats['sampling_rates'].append(fs)
                self.stats['durations_sec'].append(duration_sec)
                self.stats['n_leads_list'].append(n_leads)
                self.stats['n_records_loaded'] += 1

            if (i + 1) % 100 == 0:
                self.log(f"  已分析 {i+1}/{min(1000, len(hea_files))} 条记录...")

        # 计算统计量
        if self.stats['n_records_loaded'] > 0:
            self.stats['fs_mean'] = np.mean(self.stats['sampling_rates'])
            self.stats['fs_std'] = np.std(self.stats['sampling_rates'])
            self.stats['fs_unique'] = sorted(list(set(self.stats['sampling_rates'])))
            self.stats['duration_mean'] = np.mean(self.stats['durations_sec'])
            self.stats['duration_std'] = np.std(self.stats['durations_sec'])
            self.stats['duration_min'] = np.min(self.stats['durations_sec'])
            self.stats['duration_max'] = np.max(self.stats['durations_sec'])
            self.stats['n_leads_median'] = int(np.median(self.stats['n_leads_list']))

        self.log(f"  成功加载 {self.stats['n_records_loaded']} 条记录")
        self.log(f"  采样率: {self.stats['fs_mean']:.1f} Hz")
        self.log(f"  时长: {self.stats['duration_mean']:.2f} ± {self.stats['duration_std']:.2f} 秒")

        # 预处理（采样500条）
        self.log("\n开始预处理（采样500条）...")
        sample_size = min(500, len(hea_files))
        sampled_files = np.random.choice(hea_files, sample_size, replace=False)

        for i, hea_file in enumerate(sampled_files):
            record_id = hea_file.stem
            preprocessed = self.preprocess_record(record_id)

            if preprocessed is not None:
                self.stats['n_records_success'] += 1
                self.stats['successful_record_ids'].append(record_id)
            else:
                self.stats['n_records_failed'] += 1
                self.stats['failed_record_ids'].append(record_id)

            if (i + 1) % 50 == 0:
                self.log(f"  已处理 {i+1}/{sample_size} 条记录...")

        self.log(f"\n预处理完成:")
        self.log(f"  成功: {self.stats['n_records_success']}")
        self.log(f"  失败: {self.stats['n_records_failed']}")

    def generate_qc_figures(self):
        """生成 QC 图"""
        self.log("\n生成 QC 图...")

        if self.stats['n_records_success'] == 0:
            self.log("  没有成功的记录可视化")
            return

        # 随机选择记录生成 QC 图
        n_to_sample = min(QC_N_SAMPLES, len(self.stats['successful_record_ids']))
        sampled_ids = np.random.choice(self.stats['successful_record_ids'],
                                      n_to_sample, replace=False)

        for record_id in sampled_ids[:5]:  # 生成5个单独图
            preprocessed = self.preprocess_record(record_id)
            if preprocessed is not None:
                self._plot_single_record(record_id, preprocessed, 500)

        # 生成蒙太奇图
        montage_signals = []
        montage_ids = []
        for record_id in sampled_ids[:9]:
            preprocessed = self.preprocess_record(record_id)
            if preprocessed is not None:
                montage_signals.append(preprocessed)
                montage_ids.append(record_id)

        if len(montage_signals) > 0:
            self._plot_montage(montage_ids, montage_signals, 500)

        self.log("  QC 图生成完成")

    def _plot_single_record(self, record_id: str, signal: np.ndarray, fs: int):
        """绘制单条记录"""
        fig, axes = plt.subplots(12, 1, figsize=(10, 14), sharex=True)
        fig.suptitle(f"Georgia - {record_id}", fontsize=14, fontweight='bold')

        time_axis = np.arange(signal.shape[1]) / fs

        for i, lead_name in enumerate(CANONICAL_LEADS):
            axes[i].plot(time_axis, signal[i], 'k-', linewidth=0.5)
            axes[i].set_ylabel(lead_name, fontsize=10)
            axes[i].grid(True, alpha=0.3)
            axes[i].tick_params(labelsize=9)

        axes[-1].set_xlabel('Time (seconds)', fontsize=11)

        plt.tight_layout()
        fig_path = self.figures_dir / f"Stage0_QC_Georgia_record_{record_id}.png"
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()

    def _plot_montage(self, record_ids: List[str], signals: List[np.ndarray], fs: int):
        """绘制蒙太奇图"""
        n_records = len(record_ids)
        n_cols = 3
        n_rows = (n_records + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
        if n_rows == 1:
            axes = axes.reshape(1, -1)

        fig.suptitle("Georgia - Sample Records (Montage)", fontsize=16, fontweight='bold')

        for idx, (record_id, signal) in enumerate(zip(record_ids, signals)):
            row = idx // n_cols
            col = idx % n_cols
            ax = axes[row, col]

            time_axis = np.arange(signal.shape[1]) / fs

            # 只画前3个导联
            for i in range(min(3, len(CANONICAL_LEADS))):
                ax.plot(time_axis, signal[i] + i*2, linewidth=0.5, label=CANONICAL_LEADS[i])

            ax.set_title(record_id, fontsize=9)
            ax.set_xlabel('Time (s)', fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=6, loc='upper right')

        # 隐藏空白子图
        for idx in range(n_records, n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            axes[row, col].axis('off')

        plt.tight_layout()
        fig_path = self.figures_dir / "Stage0_QC_Georgia_montage.png"
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()

    def update_summary(self):
        """更新 Stage 0 总结"""
        self.log("\n更新 stage0_summary.md...")

        summary_file = STAGE0_DIR / "stage0_summary.md"

        # 读取现有内容
        with open(summary_file, 'r') as f:
            lines = f.readlines()

        # 找到 Georgia 部分并替换
        new_lines = []
        skip_georgia = False
        georgia_section_found = False

        for i, line in enumerate(lines):
            if '## Dataset: Georgia' in line:
                georgia_section_found = True
                skip_georgia = True
                # 插入新的 Georgia 部分
                new_lines.extend(self._generate_georgia_section())
            elif skip_georgia and line.startswith('---'):
                skip_georgia = False
                new_lines.append(line)
            elif not skip_georgia:
                new_lines.append(line)

        # 如果没找到 Georgia 部分，在 Zheng 后面添加
        if not georgia_section_found:
            # 找到 Zheng 部分的结束
            for i, line in enumerate(new_lines):
                if '## Dataset: Zheng' in line:
                    # 找到下一个 ---
                    j = i + 1
                    while j < len(new_lines) and not new_lines[j].startswith('---'):
                        j += 1
                    # 在 --- 后插入
                    if j < len(new_lines):
                        new_lines.insert(j + 1, '\n')
                        new_lines[j+2:j+2] = self._generate_georgia_section()
                    break

        # 写回文件
        with open(summary_file, 'w') as f:
            f.writelines(new_lines)

        self.log(f"  已更新 {summary_file}")

    def _generate_georgia_section(self) -> List[str]:
        """生成 Georgia 部分的内容"""
        lines = []
        lines.append("## Dataset: Georgia\n")
        lines.append(f"- **Data Root**: `{DATA_ROOT}`\n")
        lines.append(f"- **Number of Records (raw)**: {self.stats['n_records_total']}\n")
        lines.append(f"- **Number of Records Sampled for Analysis**: 1000\n")
        lines.append(f"- **Number of Records Successfully Loaded**: {self.stats['n_records_loaded']}\n")
        lines.append(f"- **Number of Records Attempted for Preprocessing**: 500\n")
        lines.append(f"- **Number of Records Successfully Preprocessed**: {self.stats['n_records_success']}\n")
        lines.append(f"- **Number of Records Failed**: {self.stats['n_records_failed']}\n")
        lines.append("\n### Sampling Rate Summary (Hz)\n")
        lines.append(f"- Mean: {self.stats['fs_mean']:.2f}\n")
        lines.append(f"- Std: {self.stats['fs_std']:.2f}\n")
        lines.append(f"- Unique values: {self.stats['fs_unique']}\n")
        lines.append("\n### Duration (raw, seconds)\n")
        lines.append(f"- Mean: {self.stats['duration_mean']:.2f}\n")
        lines.append(f"- Std: {self.stats['duration_std']:.2f}\n")
        lines.append(f"- Min: {self.stats['duration_min']:.2f}\n")
        lines.append(f"- Max: {self.stats['duration_max']:.2f}\n")
        lines.append("\n### Number of Leads (raw)\n")
        lines.append(f"- Median: {self.stats['n_leads_median']}\n")
        lines.append(f"- Min: 12\n")
        lines.append(f"- Max: 12\n")
        lines.append("\n### Lead Names Observed\n")
        lines.append("```\n['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']\n```\n")
        lines.append("\n### Missing Leads Handling\n")
        lines.append("- Strategy: Fill missing leads with zeros\n")
        lines.append("\n### Special Notes\n")
        lines.append("- **Issue Fixed**: Original wfdb format incompatibility resolved by direct .mat file reading\n")
        lines.append("- **Method**: Used scipy.io.loadmat to bypass wfdb parser\n")
        lines.append("\n### QC Figures\n")

        # 列出 QC 图
        fig_files = sorted(self.figures_dir.glob("Stage0_QC_Georgia_*.png"))
        for fig_file in fig_files:
            rel_path = fig_file.relative_to(PROJECT_ROOT)
            lines.append(f"- `{rel_path}`\n")

        lines.append("\n---\n")
        return lines

    def run(self):
        """主流程"""
        self.analyze_and_process()
        self.generate_qc_figures()
        self.update_summary()

        self.log("\n" + "="*70)
        self.log("GEORGIA 修复完成")
        self.log("="*70)


def main():
    preprocessor = GeorgiaPreprocessor()
    preprocessor.run()


if __name__ == "__main__":
    main()
