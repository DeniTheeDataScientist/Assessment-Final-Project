# This is the relevant R code for the project

#Load Packages 
library(readr)
library(dplyr)
library(spam)
library(caret)
library(PerformanceAnalytics)
library(ggplot2)


# Import data set: 
student_data <- read.csv("data.csv", sep = ";", check.names = FALSE)
head(student_data)

# EDA: 
# Summary Statistics 
summary(student_data)

dim(student_data)

