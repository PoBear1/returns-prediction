import	pandas							as		pd
import	dotenv							as		env
from	sys								import	argv
from	zoneinfo						import	ZoneInfo
from	alpaca.data.timeframe			import	TimeFrame
from	alpaca.data.models.bars			import	Bar, BarSet
from	alpaca.data.models.snapshots	import	OptionsSnapshot
from	alpaca.trading.client			import	TradingClient
from	alpaca.common.exceptions		import	APIError
from	datetime						import	datetime, timedelta
from	alpaca.data.historical			import	OptionHistoricalDataClient
from	alpaca.data.requests			import	StockBarsRequest, OptionChainRequest

keys: dict[str, str] = env.dotenv_values()

data_client: OptionHistoricalDataClient = OptionHistoricalDataClient(
	   api_key = keys["API_PUBLIC_KEY"],
	secret_key = keys["API_SECRET_KEY"]
)
asset_checking_client: TradingClient = TradingClient(
	   api_key = keys["API_PUBLIC_KEY"],
	secret_key = keys["API_SECRET_KEY"],
		 paper = True
)

underlying: str = "SPXW"

request_options_chain: OptionChainRequest = OptionChainRequest(
	underlying_symbol = underlying
)

data: dict[str, OptionsSnapshot] = data_client.get_option_chain(request_options_chain)

print(set([key[-8:] for key in data.keys()]))