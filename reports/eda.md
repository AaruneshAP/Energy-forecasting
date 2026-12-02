# EDA: ERCOT hourly demand

Data: EIA `ERCO` demand `D`, 2019-01-01 -> 2026-12-02 UTC, 69,413 hourly rows. Local-time features use `America/Chicago`. Temperature is the mean of Houston/Dallas/San Antonio/Austin **observed** values, used for exploration only.

## Hourly profile
![hourly](figures/hourly_profile.png)

- Mean demand peaks at local hour 18:00 and bottoms at 04:00.
- Peak hour by season: summer 17:00, winter 09:00.

## Daily profile
![daily](figures/daily_demand.png)

- Weekend demand is -3.6% vs weekdays on average.

## Weekly profile
![weekly](figures/weekly_profile.png)

## Seasonality
![season](figures/seasonality_month_year.png)

Per-year mean / max demand (MWh/h):

| year | mean | max | hours |
|---|---|---|---|
| 2018 | 38,978 | 40,387 | 6 |
| 2019 | 43,798 | 74,533 | 8,760 |
| 2020 | 43,376 | 74,166 | 8,784 |
| 2021 | 44,810 | 73,476 | 8,759 |
| 2022 | 49,156 | 79,830 | 8,760 |
| 2023 | 51,007 | 85,432 | 8,760 |
| 2024 | 52,798 | 85,544 | 8,784 |
| 2025 | 55,713 | 83,597 | 8,760 |
| 2026 | 58,899 | 91,075 | 8,040 |

## Temperature vs demand
![temp](figures/temperature_vs_demand.png)

- Pearson r (temperature, demand): 0.58 over 69,287 hours (linear r understates a U-shaped relation: demand rises with both heat and cold).
- Median demand is lowest in the temperature bin around 17 C.

## Same-day archived forecast (Historical Forecast API) vs observed temperature
- Over 42,984 overlapping hours, 4-city mean temperature: MAE 0.72 C, bias +0.18 C (forecast - observed).
