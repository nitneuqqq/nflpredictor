import pandas as pd

GAMES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"

games = pd.read_csv( GAMES_URL,
                       index_col = 0)

awayScore = games.away_score.dropna()
homeScore = games.home_score.dropna()

#Keeping ties as false since they didn't neither team even won
homeMean = (homeScore > awayScore).mean()

#Model has to beat this number
print(homeMean)

games["comparedScores"] = homeScore > awayScore

covid = games.groupby("season")["comparedScores"].mean()
print(covid)