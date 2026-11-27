##### Testing Script to identify proportions of branch diam to DBH ratios #####

#======================================================================#
# Loading packages and set wd
#======================================================================#
library(tidyverse)
library(ggplot2)
library(readr)
library(janitor)
library(patchwork)

setwd("/path/to/Wytham")

#======================================================================#
# Load in the dataset 
#======================================================================#

bm <- read_csv("Testing/Outputs/treeqsm_branch_metrics.csv") %>% 
  clean_names() 


#======================================================================#
# Exploratory plots
#======================================================================#

fig_1 <- bm |> 
  ggplot(aes(x = branch_diam_to_dbh_ratio)) +
  geom_histogram(bins = 200, fill = "steelblue", color = "black") +
  labs(
    title = "Branch Diameter to DBH Ratio",
    x = "Branch Diameter : DBH Ratio",
    y = "Count"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(size = 16, face = "bold"),
    axis.title = element_text(size = 13),
    axis.text = element_text(size = 11)
  )

fig_1


fig_2 <- bm |> 
  ggplot(aes(x = branch_diam_to_parent_ratio)) +
  geom_histogram(bins = 200, fill = "steelblue", color = "black") +
  labs(
    title = "Branch Diameter to Parent Diameter Ratio",
    x = "Branch Diameter : Parent Diameter Ratio",
    y = "Count"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(size = 16, face = "bold"),
    axis.title = element_text(size = 13),
    axis.text = element_text(size = 11)
  )

fig_2

fig_3 <- fig_1 | fig_2
fig_3

# Eventually the next steps to this are going to be using the 2022 data and 
# seeing which branches have fallen off, identifying those and then determining
# the mean branch diameter to DBH ratio of these individuals and seeing if there
# is then a cutoff point past which branches tend not to fall
# then need to incorporate species data with this too so would be good to
# identify species now to incorporate into the dataframe or something

