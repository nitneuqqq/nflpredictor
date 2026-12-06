import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression

GAMES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"

games = pd.read_csv( GAMES_URL,
                       index_col = 0)

played = games.dropna(subset = ["home_score", "away_score"])
played = played.loc[played["game_type"] == "REG"]

# Keeping ties as false since they didn't neither team even won
home_mean = (played.home_score > played.away_score).mean()

# 
print("Home win rate: ", home_mean)

played["home_wins"] = played.home_score > played.away_score

home_wins_by_seasons = played.groupby("season")["home_wins"].mean()

home_view = played[["home_team", "away_team", "season", "week", "away_score", "home_score"]].rename(columns={"home_team": "team", "away_team" : "opponent", "away_score" : "points_allowed", "home_score" : "points_scored"})
away_view = played[["away_team", "home_team", "season", "week", "home_score", "away_score"]].rename(columns={"away_team": "team", "home_team" : "opponent", "home_score" : "points_allowed", "away_score" : "points_scored"})
home_view["is_home"] = 1
away_view["is_home"] = 0

matches = pd.concat([home_view, away_view])
sorted_matches = matches.sort_values(by=["season", "week"])
sorted_matches["did_win"] = (sorted_matches["points_scored"] > sorted_matches["points_allowed"]).astype(int) 

sorted_matches["did_win_prev"] = sorted_matches.groupby(["team", "season"])["did_win"].shift(1)
sorted_matches["wins_before"] = sorted_matches.groupby(["team", "season"])["did_win_prev"].cumsum()

sorted_matches["games_before"] = sorted_matches.groupby(["team", "season"]).cumcount()
sorted_matches["win_percentage"] = sorted_matches["wins_before"] / sorted_matches["games_before"]

# Prediction
home_side = sorted_matches.loc[sorted_matches["is_home"] == 1]
away_side = sorted_matches.loc[sorted_matches["is_home"] == 0]

played["home_win_pct"] = home_side["win_percentage"]
played["away_win_pct"] = away_side["win_percentage"]

played["prediction"] = ~(played["home_win_pct"] < played["away_win_pct"])

played["prediction_outcome"] = (played["prediction"] == played["home_wins"])
prediction_accuracy = (played["prediction"] == played["home_wins"]).mean()

# Prediction accuracy baseline
# Better record wins
print("Record baseline accuracy(number to beat): ", prediction_accuracy)

# Point differential
sorted_matches["point_diff"] = sorted_matches["points_scored"] - sorted_matches["points_allowed"]

sorted_matches["prev_point_diff"] = sorted_matches.groupby(["team", "season"])["point_diff"].shift(1)
sorted_matches["total_point_diff"] = sorted_matches.groupby(["team", "season"])["prev_point_diff"].cumsum()
sorted_matches["avg_point_diff"] = sorted_matches["total_point_diff"] / sorted_matches["games_before"]

home_side = sorted_matches.loc[sorted_matches["is_home"] == 1]
away_side = sorted_matches.loc[sorted_matches["is_home"] == 0]

played["home_avg_point_diff"] = home_side["avg_point_diff"]
played["away_avg_point_diff"] = away_side["avg_point_diff"]

played["home_win_pct"] = played["home_win_pct"].fillna(0.5)
played["away_win_pct"] = played["away_win_pct"].fillna(0.5)
played["home_avg_point_diff"] = played["home_avg_point_diff"].fillna(0)
played["away_avg_point_diff"] = played["away_avg_point_diff"].fillna(0)

# Rest days
# No previous game for week 1 so use placeholder
played.loc[(played["week"] == 1), ["home_rest", "away_rest"]] = 7

# Feature table
feature_table = played[["season", "home_avg_point_diff", "away_avg_point_diff","home_win_pct", "away_win_pct", "home_rest", "away_rest", "home_wins"]]
feature_table = feature_table.dropna()

test_table = feature_table[(feature_table["season"] == 2026)]
test_baseline = (test_table["home_wins"]).mean()
test_record_baseline = played.loc[test_table.index, "prediction_outcome"].mean()
print("Test record baseline: ", test_record_baseline)

# Model inputs

def train_and_score(start, end):
    training_table = feature_table[((feature_table["season"] >= start) & (feature_table["season"] <= end))]
    feature_columns = ["home_avg_point_diff", "away_avg_point_diff","home_win_pct", "away_win_pct", "home_rest", "away_rest"]
    x_train = training_table[feature_columns]
    y_train = training_table["home_wins"]

    x_test = test_table[feature_columns]
    y_test = test_table["home_wins"]

    model = LogisticRegression()
    model.fit(x_train, y_train)

    x_predictions = model.predict(x_test)

    result = (x_predictions == y_test).mean()
    print("Model ", start, "-", end ,"accuracy result: ", result)
    print("Did the model beat the baseline?: " , result > test_record_baseline)

train_and_score(2016, 2025)
train_and_score(2023, 2025)
train_and_score(1999, 2025)