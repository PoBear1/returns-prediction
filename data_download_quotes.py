import	pandas						as		pd
import	dotenv						as		env
from	sys							import	argv
from	time						import	time
from	zoneinfo					import	ZoneInfo
from	alpaca.data.timeframe		import	TimeFrame
from	alpaca.data.models.quotes	import	Quote, QuoteSet
from	alpaca.trading.client		import	TradingClient
from	alpaca.data.requests		import	StockQuotesRequest
from	alpaca.common.exceptions	import	APIError
from	datetime					import	datetime, timedelta
from	alpaca.data.historical		import	StockHistoricalDataClient

keys: dict[str, str] = env.dotenv_values()

data_client: StockHistoricalDataClient = StockHistoricalDataClient(
	   api_key = keys["API_PUBLIC_KEY"],
	secret_key = keys["API_SECRET_KEY"]
)
asset_checking_client: TradingClient = TradingClient(
	   api_key = keys["API_PUBLIC_KEY"],
	secret_key = keys["API_SECRET_KEY"],
		 paper = True
)
symbols: list[str] = []
for symbol in argv[1:]:
	try:
		asset = asset_checking_client.get_asset(symbol)
		print(f"{symbol} exists with status {asset.status}, tradeable: {asset.tradable}")
		symbols.append(symbol)
	except APIError as e:
		if e.status_code == 404:
			print(f"{symbol} does not exist")
		else:
			print(f"Weird API error: {e}")
			exit()
if len(symbols) == 0:
	exit()
def fill_minute_gaps(df: pd.DataFrame, timestamp_col: str = "timestamp") -> pd.DataFrame:
	if df.empty:
		return df
	df = df.set_index(timestamp_col).sort_index()
	full_index = pd.date_range(df.index.min(), df.index.max(), freq="1min")
	was_present = df.index.to_series().reindex(full_index).notna().to_numpy()
	df = df.reindex(full_index)
	prev_price = df["close"].ffill()  # ffill computed on original (pre-gap-fill) close values
	fill_cols = ["open", "high", "low", "close", "vwap"]
	df.loc[~was_present, fill_cols] = prev_price[~was_present].to_numpy()[:, None]
	df.loc[~was_present, ["volume", "trade_count"]] = 0
	df.index.name = timestamp_col
	return df.reset_index()

timezone: ZoneInfo = ZoneInfo("America/New_York")
start_time: datetime = datetime(2020, 1, 1, 0, 0, 0, tzinfo = timezone)
end_time: datetime = datetime(2026, 8, 1, 0, 0, 0, tzinfo = timezone) 
data: dict[str, list[pd.DataFrame]] = {symbol: [] for symbol in symbols}

while start_time != end_time:
	for symbol in symbols:
		start = time()
		req_param: StockQuotesRequest = StockQuotesRequest(
			timeframe = TimeFrame.Minute,
			symbol_or_symbols = symbol,
			start = start_time,
			end = start_time + timedelta(days = 1)
		)
		data_list: QuoteSet = data_client.get_stock_quotes(req_param)
		for bar in data_list.data:
			data[symbol].append(data_list.df.reset_index().drop(columns = ["symbol"]))
		print(f"Finished processing request for symbol {symbol} between days {start_time} and {start_time + timedelta(days = 1)} after {time() - start:3.3f}s")
	start_time = start_time + timedelta(days = 1)
download_path = "quotes/{}_data.parquet"
for symbol in symbols:
	print("Downloading to \"" + (download_path.format(symbol)) + "\"...")
	final_price: pd.DataFrame = pd.concat(data[symbol], ignore_index = True)
	final_price.to_parquet(download_path.format(symbol), index = False)
	print("Downloaded to \"" + (download_path.format(symbol)) + "\".")