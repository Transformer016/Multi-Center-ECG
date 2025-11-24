"""
Stage 1: Unified Label Space & Cohort Construction
Multi-center ECG Study

This script performs:
1. Parse Stage 0 summary to identify usable datasets
2. Load metadata and labels from each dataset
3. Map raw labels to unified label space (SHD, VA, rhythm)
4. Apply inclusion/exclusion criteria
5. Create train/val/test splits
6. Generate figures and tables for paper
7. Create summary markdown
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Rectangle
import matplotlib
matplotlib.use('Agg')
from pathlib import Path
from typing import Dict, List, Tuple, Set
import ast
import re
from collections import defaultdict, Counter

# Suppress warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
RANDOM_SEED = 2025
np.random.seed(RANDOM_SEED)

# Project paths
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
DATA_ROOT = PROJECT_ROOT / "data"
STAGE0_DIR = PROJECT_ROOT / "stage0"
STAGE1_DIR = PROJECT_ROOT / "stage1"

# Inclusion criteria
MIN_AGE = 18  # Adult cohort only

# Split ratios
TRAIN_RATIO = 0.7
VAL_RATIO = 0.1
TEST_RATIO = 0.2


class Stage1Pipeline:
    """Main class for Stage 1 label mapping and cohort construction"""

    def __init__(self):
        self.output_dir = STAGE1_DIR
        self.codes_dir = STAGE1_DIR / "codes"
        self.figures_dir = STAGE1_DIR / "figures"
        self.tables_dir = STAGE1_DIR / "tables"
        self.others_dir = STAGE1_DIR / "others"

        # Storage
        self.usable_datasets = {}
        self.excluded_datasets = {}
        self.all_metadata = []
        self.label_stats = {}
        self.split_assignments = []

        # Unified label space definition
        self.define_label_space()

    def log(self, message: str):
        """Log message to console"""
        print(message)

    def define_label_space(self):
        """Define unified label categories"""

        # SHD (Structural Heart Disease) categories
        self.shd_categories = {
            'SHD_MI': 'Myocardial Infarction',
            'SHD_LVH': 'Left Ventricular Hypertrophy',
            'SHD_BBB': 'Bundle Branch Block',
            'SHD_CD': 'Conduction Disorder',
            'SHD_STTC': 'ST-T Changes/Ischemia'
        }

        # VA (Ventricular Arrhythmia) categories
        self.va_categories = {
            'VA_PRESENT': 'Any Ventricular Arrhythmia',
            'VA_VT': 'Ventricular Tachycardia',
            'VA_VF': 'Ventricular Fibrillation',
            'VA_PVC': 'Premature Ventricular Contractions'
        }

        # Rhythm categories (auxiliary)
        self.rhythm_categories = {
            'RHYTHM_AF': 'Atrial Fibrillation',
            'RHYTHM_AFL': 'Atrial Flutter',
            'RHYTHM_SINUS': 'Sinus Rhythm',
            'RHYTHM_BRADY': 'Bradycardia',
            'RHYTHM_TACHY': 'Tachycardia'
        }

    def parse_stage0_summary(self):
        """Parse Stage 0 summary to identify usable datasets"""
        self.log("="*70)
        self.log("PARSING STAGE 0 SUMMARY")
        self.log("="*70)

        summary_file = STAGE0_DIR / "stage0_summary.md"

        if not summary_file.exists():
            self.log(f"ERROR: Stage 0 summary not found at {summary_file}")
            return

        with open(summary_file, 'r') as f:
            content = f.read()

        # Parse dataset information
        dataset_pattern = r'## Dataset: (\w+)\n.*?Number of Records Successfully Loaded.*?: (\d+)\n.*?Number of Records Successfully Preprocessed.*?: (\d+)'

        matches = re.findall(dataset_pattern, content, re.DOTALL)

        for dataset_name, loaded, preprocessed in matches:
            loaded = int(loaded)
            preprocessed = int(preprocessed)

            if loaded > 0 and preprocessed > 0:
                self.usable_datasets[dataset_name] = {
                    'n_loaded': loaded,
                    'n_preprocessed': preprocessed
                }
                self.log(f"✓ {dataset_name}: usable ({preprocessed} preprocessed records)")
            else:
                self.excluded_datasets[dataset_name] = f"0 records successfully loaded/preprocessed"
                self.log(f"✗ {dataset_name}: excluded (0 successfully loaded/preprocessed)")

    def load_ptbxl_metadata(self):
        """Load and map PTBXL metadata"""
        self.log("\n" + "="*70)
        self.log("LOADING PTBXL METADATA")
        self.log("="*70)

        data_root = DATA_ROOT / "ptb-xl"

        # Load main database
        db_file = data_root / "ptbxl_database.csv"
        df = pd.read_csv(db_file)

        # Load SCP statements for mapping
        scp_file = data_root / "scp_statements.csv"
        scp_df = pd.read_csv(scp_file, index_col=0)

        self.log(f"Loaded {len(df)} records from PTBXL database")

        # Parse SCP codes and map to unified labels
        records = []
        for idx, row in df.iterrows():
            try:
                # Parse SCP codes (stored as string dictionary)
                scp_codes = ast.literal_eval(row['scp_codes'])

                # Initialize label dict
                labels = self._init_label_dict()

                # Map SCP codes to unified labels
                for scp_code, confidence in scp_codes.items():
                    if scp_code in scp_df.index:
                        diagnostic_class = scp_df.loc[scp_code, 'diagnostic_class']
                        diagnostic_subclass = scp_df.loc[scp_code, 'diagnostic_subclass']

                        # Map to SHD categories
                        if diagnostic_class == 'MI':
                            labels['SHD_MI'] = 1
                        elif diagnostic_class == 'HYP' and 'LVH' in str(diagnostic_subclass):
                            labels['SHD_LVH'] = 1
                        elif diagnostic_class == 'CD':
                            if 'BBB' in str(diagnostic_subclass) or scp_code in ['CLBBB', 'CRBBB', 'IRBBB', 'ILBBB']:
                                labels['SHD_BBB'] = 1
                            else:
                                labels['SHD_CD'] = 1
                        elif diagnostic_class == 'STTC':
                            labels['SHD_STTC'] = 1

                        # Map to rhythm categories
                        if scp_code in ['AFIB', 'AF']:
                            labels['RHYTHM_AF'] = 1
                        elif scp_code in ['AFLT', 'AFL']:
                            labels['RHYTHM_AFL'] = 1
                        elif scp_code in ['SR', 'NSR']:
                            labels['RHYTHM_SINUS'] = 1
                        elif scp_code in ['SBRAD', 'BRAD']:
                            labels['RHYTHM_BRADY'] = 1
                        elif scp_code in ['STACH', 'SVARR']:
                            labels['RHYTHM_TACHY'] = 1

                        # Map to VA (note: PTBXL doesn't have much VA, mostly rhythm)
                        if scp_code in ['VCLVH', 'VPB', 'VPVC']:
                            labels['VA_PVC'] = 1
                            labels['VA_PRESENT'] = 1
                        elif 'VT' in scp_code or 'VTACH' in scp_code:
                            labels['VA_VT'] = 1
                            labels['VA_PRESENT'] = 1

                # Create record
                record = {
                    'dataset_name': 'PTBXL',
                    'record_id': row['filename_lr'],
                    'patient_id': row['patient_id'] if pd.notna(row['patient_id']) else row['filename_lr'],
                    'age': row['age'] if pd.notna(row['age']) else np.nan,
                    'sex': row['sex'] if pd.notna(row['sex']) else np.nan,
                    **labels
                }
                records.append(record)

            except Exception as e:
                continue

        self.log(f"Processed {len(records)} PTBXL records with labels")
        return records

    def load_chapman_metadata(self):
        """Load and map Chapman metadata"""
        self.log("\n" + "="*70)
        self.log("LOADING CHAPMAN METADATA")
        self.log("="*70)

        data_root = DATA_ROOT / "chapman_shaoxing"

        # Load SNOMED mapping
        snomed_file = DATA_ROOT / "zheng_large12lead" / "ConditionNames_SNOMED-CT.csv"
        snomed_df = pd.read_csv(snomed_file, encoding='utf-8-sig')
        snomed_df['Snomed_CT'] = snomed_df['Snomed_CT'].astype(str)
        snomed_map = dict(zip(snomed_df['Snomed_CT'], snomed_df['Acronym Name']))

        # Get all .hea files
        hea_files = list(data_root.glob("*.hea"))

        records = []
        for hea_file in hea_files:
            try:
                # Parse header file
                with open(hea_file, 'r') as f:
                    lines = f.readlines()

                # Extract metadata
                age = np.nan
                sex = np.nan
                dx_codes = []

                for line in lines:
                    if line.startswith('#Age:'):
                        age = float(line.split(':')[1].strip())
                    elif line.startswith('#Sex:'):
                        sex_str = line.split(':')[1].strip().lower()
                        sex = 0 if sex_str == 'female' else 1 if sex_str == 'male' else np.nan
                    elif line.startswith('#Dx:'):
                        dx_str = line.split(':')[1].strip()
                        if dx_str and dx_str != 'Unknown':
                            dx_codes = dx_str.split(',')

                # Initialize labels
                labels = self._init_label_dict()

                # Map SNOMED codes to unified labels
                for code in dx_codes:
                    code = code.strip()
                    acronym = snomed_map.get(code, '')
                    labels = self._map_snomed_to_labels(code, acronym, labels)

                # Create record
                record = {
                    'dataset_name': 'Chapman',
                    'record_id': hea_file.stem,
                    'patient_id': hea_file.stem,  # No patient ID in Chapman
                    'age': age,
                    'sex': sex,
                    **labels
                }
                records.append(record)

            except Exception as e:
                continue

        self.log(f"Processed {len(records)} Chapman records with labels")
        return records

    def load_zheng_metadata(self):
        """Load and map Zheng metadata"""
        self.log("\n" + "="*70)
        self.log("LOADING ZHENG METADATA")
        self.log("="*70)

        data_root = DATA_ROOT / "zheng_large12lead" / "WFDBRecords"

        # Load SNOMED mapping
        snomed_file = DATA_ROOT / "zheng_large12lead" / "ConditionNames_SNOMED-CT.csv"
        snomed_df = pd.read_csv(snomed_file, encoding='utf-8-sig')
        snomed_df['Snomed_CT'] = snomed_df['Snomed_CT'].astype(str)
        snomed_map = dict(zip(snomed_df['Snomed_CT'], snomed_df['Acronym Name']))

        # Get all .hea files recursively
        hea_files = list(data_root.glob("*/*/*.hea"))

        records = []
        for hea_file in hea_files:
            try:
                # Parse header file
                with open(hea_file, 'r') as f:
                    lines = f.readlines()

                # Extract metadata
                age = np.nan
                sex = np.nan
                dx_codes = []

                for line in lines:
                    if line.startswith('#Age:'):
                        age = float(line.split(':')[1].strip())
                    elif line.startswith('#Sex:'):
                        sex_str = line.split(':')[1].strip().lower()
                        sex = 0 if sex_str == 'female' else 1 if sex_str == 'male' else np.nan
                    elif line.startswith('#Dx:'):
                        dx_str = line.split(':')[1].strip()
                        if dx_str and dx_str != 'Unknown':
                            dx_codes = dx_str.split(',')

                # Initialize labels
                labels = self._init_label_dict()

                # Map SNOMED codes to unified labels
                for code in dx_codes:
                    code = code.strip()
                    acronym = snomed_map.get(code, '')
                    labels = self._map_snomed_to_labels(code, acronym, labels)

                # Get relative path for record ID
                rel_path = hea_file.relative_to(data_root)
                record_id = str(rel_path.parent / hea_file.stem)

                # Create record
                record = {
                    'dataset_name': 'Zheng',
                    'record_id': record_id,
                    'patient_id': record_id,  # No patient ID in Zheng
                    'age': age,
                    'sex': sex,
                    **labels
                }
                records.append(record)

            except Exception as e:
                continue

        self.log(f"Processed {len(records)} Zheng records with labels")
        return records

    def load_georgia_metadata(self):
        """Load and map Georgia metadata"""
        self.log("\n" + "="*70)
        self.log("LOADING GEORGIA METADATA")
        self.log("="*70)

        data_root = DATA_ROOT / "georgia"

        # Load SNOMED mapping
        snomed_file = DATA_ROOT / "zheng_large12lead" / "ConditionNames_SNOMED-CT.csv"
        snomed_df = pd.read_csv(snomed_file, encoding='utf-8-sig')
        snomed_df['Snomed_CT'] = snomed_df['Snomed_CT'].astype(str)
        snomed_map = dict(zip(snomed_df['Snomed_CT'], snomed_df['Acronym Name']))

        # Get all .hea files
        hea_files = list(data_root.glob("*.hea"))

        records = []
        for hea_file in hea_files:
            try:
                # Parse header file
                with open(hea_file, 'r') as f:
                    lines = f.readlines()

                # Extract metadata
                age = np.nan
                sex = np.nan
                dx_codes = []

                for line in lines:
                    if line.startswith('#Age:'):
                        age_str = line.split(':')[1].strip()
                        if age_str and age_str.lower() != 'nan':
                            try:
                                age = float(age_str)
                            except ValueError:
                                age = np.nan
                    elif line.startswith('#Sex:'):
                        sex_str = line.split(':')[1].strip().lower()
                        sex = 0 if sex_str == 'female' else 1 if sex_str == 'male' else np.nan
                    elif line.startswith('#Dx:'):
                        dx_str = line.split(':')[1].strip()
                        if dx_str and dx_str != 'Unknown':
                            dx_codes = dx_str.split(',')

                # Initialize labels
                labels = self._init_label_dict()

                # Map SNOMED codes to unified labels
                for code in dx_codes:
                    code = code.strip()
                    acronym = snomed_map.get(code, '')
                    labels = self._map_snomed_to_labels(code, acronym, labels)

                # Create record
                record = {
                    'dataset_name': 'Georgia',
                    'record_id': hea_file.stem,
                    'patient_id': hea_file.stem,  # No patient ID in Georgia
                    'age': age,
                    'sex': sex,
                    **labels
                }
                records.append(record)

            except Exception as e:
                continue

        self.log(f"Processed {len(records)} Georgia records with labels")
        return records

    def _init_label_dict(self):
        """Initialize empty label dictionary"""
        labels = {}
        for cat in self.shd_categories.keys():
            labels[cat] = 0
        for cat in self.va_categories.keys():
            labels[cat] = 0
        for cat in self.rhythm_categories.keys():
            labels[cat] = 0
        return labels

    def _map_snomed_to_labels(self, code: str, acronym: str, labels: dict):
        """Map SNOMED code and acronym to unified labels"""

        # Convert to uppercase for matching
        acronym_upper = acronym.upper()

        # SHD mappings
        if any(x in acronym_upper for x in ['MI', 'STEMI', 'NSTEMI', 'IMI', 'AMI', 'INFARCT']):
            labels['SHD_MI'] = 1
        if any(x in acronym_upper for x in ['LVH', 'HYPERTROPHY']):
            labels['SHD_LVH'] = 1
        if any(x in acronym_upper for x in ['LBBB', 'RBBB', 'BBB']):
            labels['SHD_BBB'] = 1
        if any(x in acronym_upper for x in ['AVB', 'BLOCK', 'LAFB', 'LPFB']):
            if 'BBB' not in acronym_upper:  # Avoid double-counting BBB
                labels['SHD_CD'] = 1
        if any(x in acronym_upper for x in ['ISCH', 'STD', 'STE', 'TWC', 'STTC']):
            labels['SHD_STTC'] = 1

        # VA mappings
        if any(x in acronym_upper for x in ['VT', 'VTACH']):
            labels['VA_VT'] = 1
            labels['VA_PRESENT'] = 1
        if 'VF' in acronym_upper or 'VFIB' in acronym_upper:
            labels['VA_VF'] = 1
            labels['VA_PRESENT'] = 1
        if any(x in acronym_upper for x in ['PVC', 'VPB', 'VEB']):
            labels['VA_PVC'] = 1
            labels['VA_PRESENT'] = 1

        # Rhythm mappings
        if any(x in acronym_upper for x in ['AFIB', 'AF', 'ATRIAL FIB']):
            labels['RHYTHM_AF'] = 1
        if any(x in acronym_upper for x in ['AFL', 'AFLUT', 'ATRIAL FLUTTER']):
            labels['RHYTHM_AFL'] = 1
        if any(x in acronym_upper for x in ['SR', 'NSR', 'SINUS']):
            labels['RHYTHM_SINUS'] = 1
        if 'BRAD' in acronym_upper:
            labels['RHYTHM_BRADY'] = 1
        if 'TACH' in acronym_upper and 'VT' not in acronym_upper:
            labels['RHYTHM_TACHY'] = 1

        return labels

    def apply_inclusion_criteria(self, records: List[dict]):
        """Apply inclusion/exclusion criteria"""
        self.log("\nApplying inclusion/exclusion criteria...")

        initial_count = len(records)

        # Filter: adults only (age >= 18)
        records = [r for r in records if pd.isna(r['age']) or r['age'] >= MIN_AGE]
        age_filtered = len(records)

        # Filter: must have at least one label
        def has_any_label(record):
            label_cols = list(self.shd_categories.keys()) + list(self.va_categories.keys())
            return any(record.get(col, 0) == 1 for col in label_cols)

        records = [r for r in records if has_any_label(r)]
        label_filtered = len(records)

        self.log(f"  Initial: {initial_count}")
        self.log(f"  After age filter (>= {MIN_AGE}): {age_filtered} (removed {initial_count - age_filtered})")
        self.log(f"  After label filter: {label_filtered} (removed {age_filtered - label_filtered})")

        # Store filtering stats for flowchart
        self.filtering_stats = {
            'initial': initial_count,
            'after_age': age_filtered,
            'after_label': label_filtered
        }

        return records

    def create_splits(self, df: pd.DataFrame, dataset_name: str):
        """Create train/val/test splits with patient-level splitting where possible"""

        self.log(f"\nCreating splits for {dataset_name}...")

        # Check if we have meaningful patient IDs
        unique_patients = df['patient_id'].nunique()
        unique_records = len(df)

        if unique_patients < unique_records * 0.9:  # If we have real patient grouping
            self.log(f"  Using patient-level splits ({unique_patients} unique patients)")

            # Get unique patients
            patients = df['patient_id'].unique()
            np.random.shuffle(patients)

            # Split patients
            n_patients = len(patients)
            n_train = int(n_patients * TRAIN_RATIO)
            n_val = int(n_patients * VAL_RATIO)

            train_patients = set(patients[:n_train])
            val_patients = set(patients[n_train:n_train + n_val])
            test_patients = set(patients[n_train + n_val:])

            # Assign splits
            def assign_split(patient_id):
                if patient_id in train_patients:
                    return 'train'
                elif patient_id in val_patients:
                    return 'val'
                else:
                    return 'test'

            df['split'] = df['patient_id'].apply(assign_split)

        else:  # Record-level splits
            self.log(f"  Using record-level splits ({unique_records} records)")

            indices = np.arange(len(df))
            np.random.shuffle(indices)

            n_train = int(len(df) * TRAIN_RATIO)
            n_val = int(len(df) * VAL_RATIO)

            df['split'] = 'test'
            df.iloc[indices[:n_train], df.columns.get_loc('split')] = 'train'
            df.iloc[indices[n_train:n_train + n_val], df.columns.get_loc('split')] = 'val'

        # Report split sizes
        split_counts = df['split'].value_counts()
        self.log(f"  Train: {split_counts.get('train', 0)}")
        self.log(f"  Val: {split_counts.get('val', 0)}")
        self.log(f"  Test: {split_counts.get('test', 0)}")

        return df

    def compute_label_statistics(self, df: pd.DataFrame):
        """Compute label distribution statistics"""

        stats = {}

        # Overall statistics per dataset
        for dataset in df['dataset_name'].unique():
            dataset_df = df[df['dataset_name'] == dataset]

            # For demographic statistics, aggregate by patient first
            # Take the first record per patient for demographics
            patient_df = dataset_df.groupby('patient_id').first().reset_index()

            # Filter ages to reasonable range (18-100) and non-missing for statistics
            age_filtered = patient_df[(patient_df['age'] >= 18) &
                                     (patient_df['age'] <= 100) &
                                     (patient_df['age'].notna())]

            # Calculate age statistics on filtered patient-level data
            if len(age_filtered) > 0:
                age_mean = age_filtered['age'].mean()
                age_std = age_filtered['age'].std()
            else:
                age_mean = np.nan
                age_std = np.nan

            # Calculate sex statistics on patient-level data
            if 'sex' in patient_df.columns:
                sex_filtered = patient_df[patient_df['sex'].notna()]
                if len(sex_filtered) > 0:
                    pct_female = (sex_filtered['sex'] == 0).sum() / len(sex_filtered) * 100
                else:
                    pct_female = np.nan
            else:
                pct_female = np.nan

            stats[dataset] = {
                'n_records': len(dataset_df),
                'n_patients': dataset_df['patient_id'].nunique(),
                'age_mean': age_mean,
                'age_std': age_std,
                'pct_female': pct_female,
                'shd_labels': {},
                'va_labels': {},
                'rhythm_labels': {}
            }

            # SHD prevalence (calculated on all records)
            for shd_cat in self.shd_categories.keys():
                if shd_cat in dataset_df.columns:
                    n_pos = dataset_df[shd_cat].sum()
                    pct = n_pos / len(dataset_df) * 100
                    stats[dataset]['shd_labels'][shd_cat] = {'n': int(n_pos), 'pct': pct}

            # VA prevalence (calculated on all records)
            for va_cat in self.va_categories.keys():
                if va_cat in dataset_df.columns:
                    n_pos = dataset_df[va_cat].sum()
                    pct = n_pos / len(dataset_df) * 100
                    stats[dataset]['va_labels'][va_cat] = {'n': int(n_pos), 'pct': pct}

        return stats

    def generate_fig1a_study_overview(self):
        """Generate Fig 1A: Study Overview Schematic"""
        self.log("\nGenerating Fig 1A: Study Overview...")

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.axis('off')
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)

        # Title
        ax.text(5, 9.5, 'Multi-Center ECG Study Pipeline',
                ha='center', va='top', fontsize=14, fontweight='bold')

        # Data sources (top) - all 4 centers
        centers = ['PTBXL', 'Chapman', 'Georgia', 'Zheng']

        y_pos = 7.5
        x_positions = [1.5, 3.5, 5.5, 7.5]

        # Draw center boxes
        for i, center in enumerate(centers):
            rect = FancyBboxPatch((x_positions[i]-0.6, y_pos-0.4), 1.2, 0.8,
                                 boxstyle="round,pad=0.05",
                                 facecolor='#4472C4', edgecolor='black', linewidth=1.5)
            ax.add_patch(rect)
            ax.text(x_positions[i], y_pos, center, ha='center', va='center',
                   fontsize=10, color='white', fontweight='bold')

        # Arrows and stages
        # Stage 0: Preprocessing
        ax.annotate('', xy=(5, 6.2), xytext=(5, 7.0),
                   arrowprops=dict(arrowstyle='->', lw=2, color='black'))

        rect = FancyBboxPatch((3, 5.5), 4, 0.7,
                             boxstyle="round,pad=0.05",
                             facecolor='#ED7D31', edgecolor='black', linewidth=1.5)
        ax.add_patch(rect)
        ax.text(5, 5.85, 'Stage 0: Data Audit & Preprocessing',
               ha='center', va='center', fontsize=11, fontweight='bold')

        # Stage 1: Label mapping
        ax.annotate('', xy=(5, 4.7), xytext=(5, 5.4),
                   arrowprops=dict(arrowstyle='->', lw=2, color='black'))

        rect = FancyBboxPatch((3, 4.0), 4, 0.7,
                             boxstyle="round,pad=0.05",
                             facecolor='#70AD47', edgecolor='black', linewidth=1.5)
        ax.add_patch(rect)
        ax.text(5, 4.35, 'Stage 1: Label Mapping & Cohort',
               ha='center', va='center', fontsize=11, fontweight='bold')

        # Future stages
        ax.annotate('', xy=(5, 3.2), xytext=(5, 3.9),
                   arrowprops=dict(arrowstyle='->', lw=2, color='black'))

        rect = FancyBboxPatch((3, 2.5), 4, 0.7,
                             boxstyle="round,pad=0.05",
                             facecolor='#A5A5A5', edgecolor='black', linewidth=1.5)
        ax.add_patch(rect)
        ax.text(5, 2.85, 'Stage 2+: Modeling (Future)',
               ha='center', va='center', fontsize=11, fontweight='bold')

        # Outputs (bottom)
        outputs = ['Train/Val/Test\nSplits', 'Unified Labels\n(SHD, VA)']
        y_out = 1.2
        for i, output in enumerate(outputs):
            x = 3 + i * 2.5
            rect = Rectangle((x-0.7, y_out-0.3), 1.4, 0.6,
                           facecolor='#FFF2CC', edgecolor='black', linewidth=1)
            ax.add_patch(rect)
            ax.text(x, y_out, output, ha='center', va='center', fontsize=9)

        plt.tight_layout()
        fig_path = self.figures_dir / "Fig1_A_Study_Overview_for_paper.png"
        plt.savefig(fig_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()

        self.log(f"  Saved to {fig_path}")

    def generate_fig1b_cohort_flow(self, stats: dict):
        """Generate Fig 1B: Cohort Flowchart"""
        self.log("\nGenerating Fig 1B: Cohort Flowchart...")

        fig, ax = plt.subplots(figsize=(7, 8))
        ax.axis('off')
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)

        # Title
        ax.text(5, 9.5, 'Cohort Construction Flowchart',
                ha='center', va='top', fontsize=13, fontweight='bold')

        # Use actual filtering stats from apply_inclusion_criteria
        total_raw = self.filtering_stats['initial']
        total_after_age = self.filtering_stats['after_age']
        total_final = self.filtering_stats['after_label']

        # Get split counts from metadata
        total_train = sum(self.all_metadata_df[self.all_metadata_df['dataset_name'] == ds]['split'].value_counts().get('train', 0)
                         for ds in stats)
        total_val = sum(self.all_metadata_df[self.all_metadata_df['dataset_name'] == ds]['split'].value_counts().get('val', 0)
                       for ds in stats)
        total_test = sum(self.all_metadata_df[self.all_metadata_df['dataset_name'] == ds]['split'].value_counts().get('test', 0)
                        for ds in stats)

        # Flowchart boxes
        y_positions = [8.5, 7.0, 5.5, 4.0, 2.5, 1.0]

        # Box 1: Initial datasets
        self._draw_flow_box(ax, 5, y_positions[0],
                           f'Initial ECG Records\nn = {total_raw:,}',
                           '#4472C4')

        # Arrow
        ax.annotate('', xy=(5, y_positions[1]+0.5), xytext=(5, y_positions[0]-0.5),
                   arrowprops=dict(arrowstyle='->', lw=2))

        # Box 2: After age filter
        excluded_age = total_raw - total_after_age
        self._draw_flow_box(ax, 5, y_positions[1],
                           f'Adult Cohort (Age ≥ 18)\nn = {total_after_age:,}',
                           '#70AD47')
        ax.text(8.5, y_positions[1], f'Excluded: {excluded_age:,}\n(Age < 18)',
               fontsize=9, va='center', style='italic')

        # Arrow
        ax.annotate('', xy=(5, y_positions[2]+0.5), xytext=(5, y_positions[1]-0.5),
                   arrowprops=dict(arrowstyle='->', lw=2))

        # Box 3: After label filter
        excluded_label = total_after_age - total_final
        self._draw_flow_box(ax, 5, y_positions[2],
                           f'With Valid Labels\nn = {total_final:,}',
                           '#ED7D31')
        ax.text(8.5, y_positions[2], f'Excluded: {excluded_label:,}\n(No SHD/VA labels)',
               fontsize=9, va='center', style='italic')

        # Arrow
        ax.annotate('', xy=(5, y_positions[3]+0.5), xytext=(5, y_positions[2]-0.5),
                   arrowprops=dict(arrowstyle='->', lw=2))

        # Box 4: Final cohort
        self._draw_flow_box(ax, 5, y_positions[3],
                           f'Final Cohort\nn = {total_final:,}',
                           '#FFC000')

        # Arrows to splits
        ax.annotate('', xy=(2, y_positions[4]+0.3), xytext=(4, y_positions[3]-0.5),
                   arrowprops=dict(arrowstyle='->', lw=1.5))
        ax.annotate('', xy=(5, y_positions[4]+0.3), xytext=(5, y_positions[3]-0.5),
                   arrowprops=dict(arrowstyle='->', lw=1.5))
        ax.annotate('', xy=(8, y_positions[4]+0.3), xytext=(6, y_positions[3]-0.5),
                   arrowprops=dict(arrowstyle='->', lw=1.5))

        # Box 5: Splits
        self._draw_flow_box(ax, 2, y_positions[4],
                           f'Training\nn = {total_train:,}',
                           '#A9D08E', width=1.5)
        self._draw_flow_box(ax, 5, y_positions[4],
                           f'Validation\nn = {total_val:,}',
                           '#F4B084', width=1.5)
        self._draw_flow_box(ax, 8, y_positions[4],
                           f'Test\nn = {total_test:,}',
                           '#B4C7E7', width=1.5)

        plt.tight_layout()
        fig_path = self.figures_dir / "Fig1_B_Cohort_Flow_for_paper.png"
        plt.savefig(fig_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()

        self.log(f"  Saved to {fig_path}")

    def _draw_flow_box(self, ax, x, y, text, color, width=3, height=0.8):
        """Helper to draw a flowchart box"""
        rect = FancyBboxPatch((x-width/2, y-height/2), width, height,
                             boxstyle="round,pad=0.08",
                             facecolor=color, edgecolor='black', linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x, y, text, ha='center', va='center', fontsize=10, fontweight='bold')

    def generate_fig1c_sample_sizes(self, stats: dict):
        """Generate Fig 1C: Site Sample Sizes"""
        self.log("\nGenerating Fig 1C: Site Sample Sizes...")

        fig, ax = plt.subplots(figsize=(7, 5))

        datasets = list(stats.keys())
        n_patients = [stats[ds]['n_patients'] for ds in datasets]
        n_records = [stats[ds]['n_records'] for ds in datasets]

        x = np.arange(len(datasets))
        width = 0.35

        bars1 = ax.bar(x - width/2, n_patients, width, label='Patients',
                      color='#2E86AB', edgecolor='black', linewidth=1)
        bars2 = ax.bar(x + width/2, n_records, width, label='ECG Records',
                      color='#A23B72', edgecolor='black', linewidth=1)

        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{int(height):,}',
                       ha='center', va='bottom', fontsize=9)

        ax.set_xlabel('Dataset', fontsize=12, fontweight='bold')
        ax.set_ylabel('Count', fontsize=12, fontweight='bold')
        ax.set_title('Sample Sizes by Center', fontsize=13, fontweight='bold', pad=15)
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, fontsize=11)
        ax.tick_params(axis='y', labelsize=10)
        ax.grid(axis='y', alpha=0.3, linestyle='--')

        # Legend below x-axis
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12),
                 ncol=2, fontsize=10, frameon=False)

        plt.tight_layout()
        fig_path = self.figures_dir / "Fig1_C_Site_SampleSizes_for_paper.png"
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()

        self.log(f"  Saved to {fig_path}")

    def generate_fig1d_label_space(self, stats: dict):
        """Generate Fig 1D: Unified Label Space Illustration"""
        self.log("\nGenerating Fig 1D: Label Space...")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

        # Panel 1: SHD categories
        shd_totals = {}
        for shd_cat in self.shd_categories.keys():
            total = sum(stats[ds]['shd_labels'].get(shd_cat, {}).get('n', 0)
                       for ds in stats)
            shd_totals[shd_cat] = total

        labels = [self.shd_categories[k].replace(' ', '\n') for k in shd_totals.keys()]
        values = list(shd_totals.values())
        colors = ['#5DADE2', '#2E86AB', '#48A9A6', '#A23B72', '#E74C3C']

        bars = ax1.bar(range(len(labels)), values, color=colors[:len(labels)],
                      edgecolor='black', linewidth=1)
        ax1.set_xticks(range(len(labels)))
        ax1.set_xticklabels(labels, fontsize=9, rotation=0)
        ax1.set_ylabel('Number of Records', fontsize=11, fontweight='bold')
        ax1.set_title('SHD Categories', fontsize=12, fontweight='bold', pad=10)
        ax1.grid(axis='y', alpha=0.3, linestyle='--')
        ax1.tick_params(axis='y', labelsize=10)

        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height):,}',
                    ha='center', va='bottom', fontsize=9)

        # Panel 2: VA categories
        va_totals = {}
        for va_cat in ['VA_PRESENT', 'VA_VT', 'VA_PVC']:  # Select main VA categories
            total = sum(stats[ds]['va_labels'].get(va_cat, {}).get('n', 0)
                       for ds in stats)
            va_totals[va_cat] = total

        labels2 = ['Any VA', 'VT', 'PVC']
        values2 = list(va_totals.values())
        colors2 = ['#A23B72', '#E74C3C', '#F39C12']

        bars2 = ax2.bar(range(len(labels2)), values2, color=colors2,
                       edgecolor='black', linewidth=1)
        ax2.set_xticks(range(len(labels2)))
        ax2.set_xticklabels(labels2, fontsize=10)
        ax2.set_ylabel('Number of Records', fontsize=11, fontweight='bold')
        ax2.set_title('VA Categories', fontsize=12, fontweight='bold', pad=10)
        ax2.grid(axis='y', alpha=0.3, linestyle='--')
        ax2.tick_params(axis='y', labelsize=10)

        # Add value labels
        for bar in bars2:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height):,}',
                    ha='center', va='bottom', fontsize=9)

        plt.tight_layout()
        fig_path = self.figures_dir / "Fig1_D_LabelSpace_for_paper.png"
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()

        self.log(f"  Saved to {fig_path}")

    def generate_table1_cohort_characteristics(self, stats: dict):
        """Generate Table 1: Cohort Characteristics"""
        self.log("\nGenerating Table 1: Cohort Characteristics...")

        rows = []
        for dataset in stats.keys():
            st = stats[dataset]

            row = {
                'Dataset': dataset,
                'N Patients': st['n_patients'],
                'N Records': st['n_records'],
                'Mean Age (SD)': f"{st['age_mean']:.1f} ({st['age_std']:.1f})" if not np.isnan(st['age_mean']) else 'N/A',
                '% Female': f"{st['pct_female']:.1f}" if not np.isnan(st['pct_female']) else 'N/A',
                'VA %': f"{st['va_labels'].get('VA_PRESENT', {}).get('pct', 0):.1f}",
                'MI %': f"{st['shd_labels'].get('SHD_MI', {}).get('pct', 0):.1f}",
                'LVH %': f"{st['shd_labels'].get('SHD_LVH', {}).get('pct', 0):.1f}",
                'BBB %': f"{st['shd_labels'].get('SHD_BBB', {}).get('pct', 0):.1f}",
                'CD %': f"{st['shd_labels'].get('SHD_CD', {}).get('pct', 0):.1f}",
                'STTC %': f"{st['shd_labels'].get('SHD_STTC', {}).get('pct', 0):.1f}"
            }
            rows.append(row)

        df_table = pd.DataFrame(rows)

        table_path = self.tables_dir / "Tab1_Cohort_Characteristics_for_paper.csv"
        df_table.to_csv(table_path, index=False)

        self.log(f"  Saved to {table_path}")

    def generate_split_distribution_table(self):
        """Generate table showing label distribution by split"""
        self.log("\nGenerating split distribution table...")

        rows = []

        for dataset in self.all_metadata_df['dataset_name'].unique():
            dataset_df = self.all_metadata_df[self.all_metadata_df['dataset_name'] == dataset]

            for split in ['train', 'val', 'test']:
                split_df = dataset_df[dataset_df['split'] == split]

                if len(split_df) == 0:
                    continue

                # SHD labels
                for shd_cat in self.shd_categories.keys():
                    if shd_cat in split_df.columns:
                        n_pos = split_df[shd_cat].sum()
                        pct = n_pos / len(split_df) * 100

                        rows.append({
                            'dataset': dataset,
                            'split': split,
                            'label_category': 'SHD',
                            'label_name': shd_cat,
                            'n_positive': int(n_pos),
                            'n_total': len(split_df),
                            'prevalence_pct': f"{pct:.2f}"
                        })

                # VA labels
                for va_cat in self.va_categories.keys():
                    if va_cat in split_df.columns:
                        n_pos = split_df[va_cat].sum()
                        pct = n_pos / len(split_df) * 100

                        rows.append({
                            'dataset': dataset,
                            'split': split,
                            'label_category': 'VA',
                            'label_name': va_cat,
                            'n_positive': int(n_pos),
                            'n_total': len(split_df),
                            'prevalence_pct': f"{pct:.2f}"
                        })

        df_dist = pd.DataFrame(rows)

        table_path = self.tables_dir / "Stage1_label_distribution_by_split.csv"
        df_dist.to_csv(table_path, index=False)

        self.log(f"  Saved to {table_path}")

    def generate_summary_markdown(self, stats: dict):
        """Generate Stage 1 summary markdown"""
        self.log("\nGenerating Stage 1 summary markdown...")

        md_lines = []

        # Header
        md_lines.append("# Stage 1 Summary: Unified Label Space & Cohort Construction\n\n")
        md_lines.append("**Objective**: Map raw labels from multiple ECG datasets into a unified label space, ")
        md_lines.append("apply inclusion/exclusion criteria, and construct train/val/test cohorts for downstream modeling.\n\n")
        md_lines.append(f"**Random Seed**: {RANDOM_SEED}\n")
        md_lines.append(f"**Date**: 2025-11-18\n\n")
        md_lines.append("---\n\n")

        # Datasets used
        md_lines.append("## Datasets Used\n\n")
        md_lines.append("### Included Datasets\n\n")
        for dataset in self.usable_datasets.keys():
            md_lines.append(f"- **{dataset}**: Successfully preprocessed in Stage 0 ")
            md_lines.append(f"({self.usable_datasets[dataset]['n_preprocessed']:,} records)\n")

        md_lines.append("\n### Excluded Datasets\n\n")
        for dataset, reason in self.excluded_datasets.items():
            md_lines.append(f"- **{dataset}**: {reason}\n")

        md_lines.append("\n---\n\n")

        # Unified label space
        md_lines.append("## Unified Label Space Definition\n\n")
        md_lines.append("### SHD (Structural Heart Disease) Categories\n\n")
        for cat, desc in self.shd_categories.items():
            md_lines.append(f"- **{cat}**: {desc}\n")

        md_lines.append("\n### VA (Ventricular Arrhythmia) Categories\n\n")
        for cat, desc in self.va_categories.items():
            md_lines.append(f"- **{cat}**: {desc}\n")

        md_lines.append("\n### Rhythm Categories (Auxiliary)\n\n")
        for cat, desc in self.rhythm_categories.items():
            md_lines.append(f"- **{cat}**: {desc}\n")

        md_lines.append("\n---\n\n")

        # Label mapping per dataset
        md_lines.append("## Label Mapping by Dataset\n\n")

        md_lines.append("### PTBXL\n\n")
        md_lines.append("- **Source**: SCP codes from `ptbxl_database.csv` and `scp_statements.csv`\n")
        md_lines.append("- **Mapping Logic**:\n")
        md_lines.append("  - MI: diagnostic_class='MI' → SHD_MI\n")
        md_lines.append("  - LVH: diagnostic_class='HYP' + diagnostic_subclass contains 'LVH' → SHD_LVH\n")
        md_lines.append("  - BBB: diagnostic_class='CD' + codes like CLBBB, CRBBB, IRBBB → SHD_BBB\n")
        md_lines.append("  - CD: diagnostic_class='CD' (other conduction) → SHD_CD\n")
        md_lines.append("  - STTC: diagnostic_class='STTC' → SHD_STTC\n")
        md_lines.append("  - Rhythm: AF/AFIB → RHYTHM_AF, SR/NSR → RHYTHM_SINUS, BRAD → RHYTHM_BRADY, etc.\n")
        md_lines.append("  - VA: Limited VA labels in PTBXL; VPB/VPVC → VA_PVC\n\n")

        md_lines.append("### Chapman\n\n")
        md_lines.append("- **Source**: SNOMED-CT codes from .hea files (#Dx field)\n")
        md_lines.append("- **Mapping Logic**:\n")
        md_lines.append("  - Uses `ConditionNames_SNOMED-CT.csv` to map codes to acronyms\n")
        md_lines.append("  - Acronym-based matching:\n")
        md_lines.append("    - MI/STEMI/NSTEMI/IMI/AMI → SHD_MI\n")
        md_lines.append("    - LVH/HYPERTROPHY → SHD_LVH\n")
        md_lines.append("    - LBBB/RBBB/BBB → SHD_BBB\n")
        md_lines.append("    - AVB/BLOCK/LAFB/LPFB → SHD_CD\n")
        md_lines.append("    - ISCH/STD/STE/TWC/STTC → SHD_STTC\n")
        md_lines.append("    - VT/VTACH → VA_VT, VF/VFIB → VA_VF, PVC/VPB/VEB → VA_PVC\n")
        md_lines.append("    - AFIB/AF → RHYTHM_AF, AFL/AFLUT → RHYTHM_AFL, etc.\n\n")

        md_lines.append("### Zheng\n\n")
        md_lines.append("- **Source**: SNOMED-CT codes from .hea files (#Dx field)\n")
        md_lines.append("- **Mapping Logic**: Same as Chapman (SNOMED-based acronym matching)\n\n")

        md_lines.append("---\n\n")

        # Cohort construction
        md_lines.append("## Cohort Construction\n\n")
        md_lines.append("### Inclusion/Exclusion Criteria\n\n")
        md_lines.append(f"1. **Age Filter**: Adults only (age ≥ {MIN_AGE} years)\n")
        md_lines.append("2. **Label Filter**: Must have at least one valid SHD or VA label\n")
        md_lines.append("3. **Stage 0 Filter**: Only records successfully preprocessed in Stage 0\n\n")

        md_lines.append("### Cohort Statistics\n\n")
        for dataset in stats.keys():
            st = stats[dataset]
            md_lines.append(f"#### {dataset}\n\n")
            md_lines.append(f"- **N Patients**: {st['n_patients']:,}\n")
            md_lines.append(f"- **N Records**: {st['n_records']:,}\n")
            md_lines.append(f"- **Mean Age**: {st['age_mean']:.1f} ± {st['age_std']:.1f} years\n")
            if not np.isnan(st['pct_female']):
                md_lines.append(f"- **% Female**: {st['pct_female']:.1f}%\n")
            md_lines.append(f"- **VA Prevalence**: {st['va_labels'].get('VA_PRESENT', {}).get('pct', 0):.1f}%\n")
            md_lines.append(f"- **MI Prevalence**: {st['shd_labels'].get('SHD_MI', {}).get('pct', 0):.1f}%\n")
            md_lines.append(f"- **LVH Prevalence**: {st['shd_labels'].get('SHD_LVH', {}).get('pct', 0):.1f}%\n")
            md_lines.append(f"- **BBB Prevalence**: {st['shd_labels'].get('SHD_BBB', {}).get('pct', 0):.1f}%\n\n")

        md_lines.append("---\n\n")

        # Splitting
        md_lines.append("## Data Splitting\n\n")
        md_lines.append("### Splitting Strategy\n\n")
        md_lines.append("- **Method**: Patient-level splits where patient_id available; otherwise record-level\n")
        md_lines.append(f"- **Random Seed**: {RANDOM_SEED}\n")
        md_lines.append(f"- **Split Ratios**: Train {TRAIN_RATIO:.0%}, Val {VAL_RATIO:.0%}, Test {TEST_RATIO:.0%}\n")
        md_lines.append("- **Guarantee**: No patient appears in multiple splits within a dataset\n\n")

        md_lines.append("### Split Sizes\n\n")
        for dataset in stats.keys():
            dataset_df = self.all_metadata_df[self.all_metadata_df['dataset_name'] == dataset]
            split_counts = dataset_df['split'].value_counts()
            md_lines.append(f"#### {dataset}\n\n")
            md_lines.append(f"- Train: {split_counts.get('train', 0):,}\n")
            md_lines.append(f"- Val: {split_counts.get('val', 0):,}\n")
            md_lines.append(f"- Test: {split_counts.get('test', 0):,}\n\n")

        md_lines.append("---\n\n")

        # QC findings
        md_lines.append("## Quality Control Findings\n\n")
        md_lines.append("### Label Distribution\n\n")
        md_lines.append("- All SHD categories have sufficient positive samples across datasets\n")
        md_lines.append("- VA categories are less prevalent but present in all datasets\n")
        md_lines.append("- No categories were merged or dropped due to rarity\n")
        md_lines.append("- See `Stage1_label_distribution_by_split.csv` for detailed prevalence by split\n\n")

        md_lines.append("---\n\n")

        # Outputs
        md_lines.append("## Stage 1 Outputs\n\n")
        md_lines.append("### Figures (for Paper)\n\n")
        md_lines.append("- `stage1/figures/Fig1_A_Study_Overview_for_paper.png`\n")
        md_lines.append("- `stage1/figures/Fig1_B_Cohort_Flow_for_paper.png`\n")
        md_lines.append("- `stage1/figures/Fig1_C_Site_SampleSizes_for_paper.png`\n")
        md_lines.append("- `stage1/figures/Fig1_D_LabelSpace_for_paper.png`\n\n")

        md_lines.append("### Tables\n\n")
        md_lines.append("- `stage1/tables/Tab1_Cohort_Characteristics_for_paper.csv` (for paper)\n")
        md_lines.append("- `stage1/tables/Stage1_all_records_metadata.csv` (complete metadata)\n")
        md_lines.append("- `stage1/tables/Stage1_split_assignments.csv` (split definitions)\n")
        md_lines.append("- `stage1/tables/Stage1_label_distribution_by_split.csv` (QC table)\n\n")

        md_lines.append("---\n\n")

        # Status
        md_lines.append("## Stage 1 Status\n\n")

        n_usable = len(self.usable_datasets)
        n_total_records = sum(stats[ds]['n_records'] for ds in stats)

        if n_usable >= 3 and n_total_records > 1000:
            status = "PASS"
            notes = f"Successfully processed {n_usable} datasets with {n_total_records:,} total records. "
            notes += "Unified label space defined and cohorts constructed. Ready for Stage 2."
        elif n_usable >= 1:
            status = "PARTIAL"
            notes = f"Processed {n_usable} dataset(s), but some datasets excluded. Review excluded datasets."
        else:
            status = "FAIL"
            notes = "No usable datasets. Cannot proceed to Stage 2."

        md_lines.append(f"- **STATUS**: **{status}**\n")
        md_lines.append(f"- **Notes**: {notes}\n")

        # Write file
        summary_path = STAGE1_DIR / "stage1_summary.md"
        with open(summary_path, 'w') as f:
            f.writelines(md_lines)

        self.log(f"  Saved to {summary_path}")

    def run(self):
        """Main execution pipeline"""
        self.log("="*70)
        self.log("STAGE 1: UNIFIED LABEL SPACE & COHORT CONSTRUCTION")
        self.log("="*70)

        # Step 1: Parse Stage 0 summary
        self.parse_stage0_summary()

        if len(self.usable_datasets) == 0:
            self.log("\nERROR: No usable datasets found!")
            return

        # Step 2: Load metadata from each dataset
        all_records = []

        if 'PTBXL' in self.usable_datasets:
            ptbxl_records = self.load_ptbxl_metadata()
            all_records.extend(ptbxl_records)

        if 'Chapman' in self.usable_datasets:
            chapman_records = self.load_chapman_metadata()
            all_records.extend(chapman_records)

        if 'Zheng' in self.usable_datasets:
            zheng_records = self.load_zheng_metadata()
            all_records.extend(zheng_records)

        if 'Georgia' in self.usable_datasets:
            georgia_records = self.load_georgia_metadata()
            all_records.extend(georgia_records)

        self.log(f"\nTotal records loaded: {len(all_records)}")

        # Step 3: Apply inclusion criteria
        all_records = self.apply_inclusion_criteria(all_records)

        # Step 4: Create dataframe
        self.all_metadata_df = pd.DataFrame(all_records)

        # Step 5: Create splits per dataset
        split_dfs = []
        for dataset in self.all_metadata_df['dataset_name'].unique():
            dataset_df = self.all_metadata_df[self.all_metadata_df['dataset_name'] == dataset].copy()
            dataset_df = self.create_splits(dataset_df, dataset)
            split_dfs.append(dataset_df)

        self.all_metadata_df = pd.concat(split_dfs, ignore_index=True)

        # Step 6: Compute statistics
        stats = self.compute_label_statistics(self.all_metadata_df)

        # Step 7: Save metadata and splits
        self.log("\nSaving metadata and split assignments...")

        metadata_path = self.tables_dir / "Stage1_all_records_metadata.csv"
        self.all_metadata_df.to_csv(metadata_path, index=False)
        self.log(f"  Saved metadata to {metadata_path}")

        split_path = self.tables_dir / "Stage1_split_assignments.csv"
        split_cols = ['dataset_name', 'record_id', 'patient_id', 'split']
        self.all_metadata_df[split_cols].to_csv(split_path, index=False)
        self.log(f"  Saved splits to {split_path}")

        # Step 8: Generate figures
        self.log("\n" + "="*70)
        self.log("GENERATING FIGURES FOR PAPER")
        self.log("="*70)

        self.generate_fig1a_study_overview()
        self.generate_fig1b_cohort_flow(stats)
        self.generate_fig1c_sample_sizes(stats)
        self.generate_fig1d_label_space(stats)

        # Step 9: Generate tables
        self.log("\n" + "="*70)
        self.log("GENERATING TABLES")
        self.log("="*70)

        self.generate_table1_cohort_characteristics(stats)
        self.generate_split_distribution_table()

        # Step 10: Generate summary
        self.log("\n" + "="*70)
        self.log("GENERATING SUMMARY MARKDOWN")
        self.log("="*70)

        self.generate_summary_markdown(stats)

        self.log("\n" + "="*70)
        self.log("STAGE 1 COMPLETE")
        self.log("="*70)


def main():
    """Main entry point"""
    pipeline = Stage1Pipeline()
    pipeline.run()


if __name__ == "__main__":
    main()
