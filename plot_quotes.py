import pandas as pd
import polars as pl
import numpy as np
import ret_math.fast_plot as fast_plot

quotes = pd.read_parquet("quotes/EWL_data.parquet")
fast_plot.plot(quotes, ["bid_price", "ask_price"])