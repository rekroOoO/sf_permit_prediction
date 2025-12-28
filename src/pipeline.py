import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import os
from sklearn.preprocessing import LabelEncoder


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data')
FILE_NAME = 'Building_Permits.csv'

def load_and_clean_data(path, filename):
    """
    Loads data and performs initial cleaning: column renaming, 
    dropping ID columns and Target leaks.
    """
    print("Loading data...")
    df = pd.read_csv(f"{path}//{filename}", low_memory=False)
    
    # 1. Standardize Column Names
    df.columns = df.columns.str.strip().str.replace(' ', '_').str.lower()
    
    # 2. Handle Target Variable (Ground Truth)
    df = df.dropna(subset=['estimated_cost'])
    
    # 3. Drop Leakage and Irrelevant Columns
    # 'revised_cost' is leakage (future knowledge).
    # 'completed_date' is leakage (implies project success).
    drop_cols = [
        'record_id', 'description', 'permit_number', 
        'revised_cost', 'completed_date', 'permit_expiration_date',
        'first_construction_document_date', 'plansets',
        'unit', 'unit_suffix', 'street_number_suffix',
        'existing_construction_type_description', 
        'proposed_construction_type_description',
        'location', 'supervisor_district' # Redundant with Zip/Neighborhood
    ]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')

    # 4. Binary Mapping
    binary_map = {'Y': 1, 'N': 0}
    bin_cols = ['tidf_compliance', 'voluntary_soft-story_retrofit', 'structural_notification',
                'fire_only_permit', 'site_permit']
    for col in bin_cols:
        if col in df.columns:
            df[col] = df[col].map(binary_map).fillna(0).astype(int)
            
    # 5. Site Permit Logic (If Approved, it's a site permit)
    approved_status = ['issued', 'complete', 'approved', 'reinstated']
    is_approved = df['current_status'].str.lower().isin(approved_status)
    df.loc[is_approved, 'site_permit'] = df.loc[is_approved, 'site_permit'].fillna(1.0).astype(int)
    df['site_permit'] = df['site_permit'].fillna(0.0).astype(int)

    return df

def impute_location_data(df):
    """
    Hierarchical Imputation: Block -> Street Name -> Zipcode/Neighborhood.
    Also handles Contextual Street Suffix imputation.
    """
    print("Imputing Location Data...")
    
    # --- A. Contextual Street Suffix ---
    suffix_map = df.dropna(subset=['street_suffix']).groupby('street_name')['street_suffix'].agg(
        lambda x: x.mode()[0] if not x.mode().empty else np.nan
    )
    df['street_suffix'] = df['street_suffix'].fillna(df['street_name'].map(suffix_map))
    # Fallback to global mode only if Street Name was unique/unknown
    df['street_suffix'] = df['street_suffix'].fillna(df['street_suffix'].mode()[0])
    
    df['street_number'] = df['street_number'].astype(str).str.extract(r'(\d+)').astype(int)
    df['block'] = df['block'].astype(str).str.extract(r'(\d+)').astype(int)
    df['lot'] = df['lot'].astype(str).str.extract(r'(\d+)').astype(int)

    # --- B. Hierarchical Zipcode & Neighborhood ---
    # 1. Create Maps
    # Block -> Zipcode
    block_zip_map = df.dropna(subset=['zipcode']).groupby('block')['zipcode'].agg(
        lambda x: x.mode()[0] if not x.mode().empty else x.iloc[0]
    )
    # Block -> Neighborhood
    block_neigh_map = df.dropna(subset=['neighborhoods_-_analysis_boundaries']).groupby('block')['neighborhoods_-_analysis_boundaries'].agg(
        lambda x: x.mode()[0] if not x.mode().empty else x.iloc[0]
    )
    
    # 2. Apply Maps
    df['zipcode'] = df['zipcode'].fillna(df['block'].map(block_zip_map))
    df['neighborhoods_-_analysis_boundaries'] = df['neighborhoods_-_analysis_boundaries'].fillna(
        df['block'].map(block_neigh_map)
    )
    
    # 3. Fallback and Cleanup
    # If block didn't help, fill Zip with Mode
    df['zipcode'] = df['zipcode'].fillna(df['zipcode'].mode()[0])
    df['zipcode'] = df['zipcode'].astype(int).astype(str)
    
    df['neighborhoods_-_analysis_boundaries'] = df['neighborhoods_-_analysis_boundaries'].fillna('Unknown')
    
    return df

def impute_domain_data(df):
    """
    Imputes Stories, Units, Use, and Type based on Permit Type Definition logic.
    """
    print("Imputing Domain Data (Stories, Use, Units)...")
    
    # Define Categories
    new_types = ['new construction', 'new construction wood frame']
    demo_types = ['demolitions']
    
    is_new = df['permit_type_definition'].str.lower().isin(new_types)
    is_demo = df['permit_type_definition'].str.lower().isin(demo_types)
    is_reno = (~is_new) & (~is_demo)

    # --- 1. STORIES & UNITS ---
    for base in ['stories', 'units']:
        ex_col = f'number_of_existing_{base}' if base == 'stories' else f'existing_{base}'
        pr_col = f'number_of_proposed_{base}' if base == 'stories' else f'proposed_{base}'
        
        # New Construction: Existing is 0. Proposed is Median of Zipcode.
        df.loc[is_new, ex_col] = 0
        zip_median = df[is_new].groupby('zipcode')[pr_col].transform('median')
        # Global fallback if zipcode has no new constructions
        zip_median = zip_median.fillna(df.loc[is_new, pr_col].median())
        df.loc[is_new, pr_col] = df.loc[is_new, pr_col].fillna(zip_median)
        
        # Demolitions: Proposed is 0.
        df.loc[is_demo, pr_col] = 0
        
        # Renovations: Swap logic. If Proposed missing, copy Existing (and vice versa).
        df.loc[is_reno, pr_col] = df.loc[is_reno, pr_col].fillna(df.loc[is_reno, ex_col])
        df.loc[is_reno, ex_col] = df.loc[is_reno, ex_col].fillna(df.loc[is_reno, pr_col])
        
        # Final Cleanup (e.g. Signs/Grading where both might be NaN)
        df[ex_col] = df[ex_col].fillna(0)
        df[pr_col] = df[pr_col].fillna(0)

    # --- 2. USE CODES (Critical Predictor) ---
    df['existing_use'] = df['existing_use'].fillna('Unknown')
    df['proposed_use'] = df['proposed_use'].fillna('Unknown')
    
    # New Construction: Existing Use was 'Vacant'
    df.loc[is_new, 'existing_use'] = 'Vacant'
    
    # Demolition: Proposed Use will be 'Vacant'
    df.loc[is_demo, 'proposed_use'] = 'Vacant'
    
    # Renovations: If 'Unknown' in Proposed, assume it stays same as Existing
    mask_unk_prop = (is_reno) & (df['proposed_use'] == 'Unknown')
    df.loc[mask_unk_prop, 'proposed_use'] = df.loc[mask_unk_prop, 'existing_use']
    
    # If Existing was Unknown, assume it was same as Proposed
    mask_unk_exist = (is_reno) & (df['existing_use'] == 'Unknown')
    df.loc[mask_unk_exist, 'existing_use'] = df.loc[mask_unk_exist, 'proposed_use']

    # --- 3. CONSTRUCTION TYPE ---
    # Simple forward/back fill logic, defaulting to Wood Frame (5.0) for SF
    df['proposed_construction_type'] = df['proposed_construction_type'].fillna(df['existing_construction_type']).fillna(5.0)
    df['existing_construction_type'] = df['existing_construction_type'].fillna(df['proposed_construction_type']).fillna(5.0)

    return df

def feature_engineering_and_encoding(df):
    """
    Creates Time Features and Encodes Categorical Data.
    """
    print("Engineering Features & Encoding...")
    
    # --- Time Features ---
    # Convert to datetime
    df['filed_date'] = pd.to_datetime(df['filed_date'])
    df['issued_date'] = pd.to_datetime(df['issued_date'])
    
    # Impute missing issued_date using median lag
    wait_time = (df['issued_date'] - df['filed_date']).median()
    df['issued_date'] = df['issued_date'].fillna(df['filed_date'] + wait_time)
    
    # Create 'Bureaucratic Delay' Feature
    df['days_to_issue'] = (df['issued_date'] - df['filed_date']).dt.days.clip(lower=0)
    
    # Seasonality Features
    df['issue_year'] = df['issued_date'].dt.year
    df['issue_month'] = df['issued_date'].dt.month
    
    # Drop raw date columns
    df = df.drop(columns=['filed_date', 'issued_date', 'permit_creation_date', 'current_status_date'], errors='ignore')

    # --- Encoding ---
    # Label Encode High Cardinality Columns
    high_card_cols = [
        'neighborhoods_-_analysis_boundaries', 'street_name', 'street_suffix', 
        'zipcode', 'existing_use', 'proposed_use'
    ]
    
    le = LabelEncoder()
    for col in high_card_cols:
        df[col] = df[col].astype(str)
        df[col] = le.fit_transform(df[col])
        
    # One-Hot Encode Low Cardinality / Nominal Columns
    # 'permit_type' is numeric (1-8) but represents categories, so we dummy it.
    df = pd.get_dummies(df, columns=['permit_type_definition', 'current_status', 'permit_type'], drop_first=True)
    
    return df

def main():
    # 1. Load
    data = load_and_clean_data(DATA_PATH, FILE_NAME)
    
    # 2. Impute Location
    data = impute_location_data(data)
    
    # 3. Impute Domain Specifics
    data = impute_domain_data(data)
    
    # 4. Feature Engineering & Encoding
    data_ready = feature_engineering_and_encoding(data)
    
    print("\n--- Pipeline Complete ---")
    print(f"Final Shape: {data_ready.shape}")
    print("Missing Values Remaining:")
    print(data_ready.isnull().sum().sum())
    
    # Optional: Save to CSV for Modeling
    # data_ready.to_csv('SF_Permits_Processed.csv', index=False)
    
    return data_ready

if __name__ == "__main__":
    df_final = main()
    print(df_final.head())