###### Script to change the mat file names to include species ID ######

setwd("/path/to/Wytham")

#======================================================================#
# Loading necessary packages
#======================================================================#

library(tidyverse)
library(readr)
library(janitor)

#======================================================================#
# Load in necessary data and folders
#======================================================================#

og_names <- list.files("D:/Jack/Wytham/2015/Raw/DATA_QSM_opt")

summary_data <- read.csv("D:/Jack/Wytham/2015/analysis_and_figures/analysis_and_figures/LINKED_tls_census.csv")

#======================================================================#
# Convert the names of the files
#======================================================================#

folder <- "D:/Jack/Wytham/2015/Raw/DATA_QSM_opt"

# extract tree ID from filename
get_tree_id <- function(fname) {
  base <- sub("\\.mat$", "", fname)
  first_part <- sub("-.*$", "", base)
  tid <- sub("^.*_", "", first_part)
  trimws(tid)
}

# species code: 1st and 5th letter
make_species_code <- function(sp) {
  # convert to uppercase strings
  sp <- toupper(trimws(sp))
  
  # create a logical vector for valid entries
  valid <- !is.na(sp) & nchar(sp) >= 1
  
  # initialize output as NA
  out <- rep(NA_character_, length(sp))
  
  # for valid entries, extract 1st and 5th letters (if 5th exists)
  out[valid] <- paste0(
    substr(sp[valid], 1, 1),
    ifelse(nchar(sp[valid]) >= 5,
           substr(sp[valid], 5, 5),
           "")        # if species name too short, add empty string
  )
  
  out
}


# get tree IDs from filenames
tree_ids <- vapply(og_names, get_tree_id, character(1))

# match to summary_data$Tree_ID
summary_data$Tree_ID <- trimws(as.character(summary_data$Tree_ID))
idx <- match(tree_ids, summary_data$Tree_ID)

# extract species codes
species_full <- summary_data$species[idx]
species_code <- make_species_code(species_full)

# build new filenames
new_names <- mapply(function(old, tid, code) {
  if (is.na(code) || code == "") return(old)
  sub(
    paste0("(_", tid, ")(-)"),
    paste0("\\1_", code, "\\2"),
    old
  )
}, og_names, tree_ids, species_code)

# preview
data.frame(
  old = og_names,
  tree_id = tree_ids,
  species_full = species_full,
  species_code = species_code,
  new = new_names,
  stringsAsFactors = FALSE
) |> head(20)

#======================================================================#
# If preview accepted then convert folder
#======================================================================#

file.rename(
  file.path(folder, og_names),
  file.path(folder, new_names)
)


#======================================================================#
# Identification of species numbers
#======================================================================#

table(summary_data$species)

