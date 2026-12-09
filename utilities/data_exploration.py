import pandas as pd



def show_counts_and_frequencies_of(df, column):
    df1 = df[f"{column}"].value_counts().to_frame().reset_index()
    df2 = df[f"{column}"].value_counts(normalize=True).to_frame().reset_index()
    df2["proportion"] = round(df2["proportion"], 3)
    df = pd.merge(df1, df2, on = column)
    return df