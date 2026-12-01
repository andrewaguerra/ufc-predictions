library(tidyverse)
library(here)

df <- read_csv(here("Data/fight_data_raw.csv"), show_col_types = FALSE)

# Clean head-to-head data
df <- df %>% 
  # Deselect fields that will not be used in the model
  select(-UFC_Page, -cards, -fights, -fight_data) %>%
  # Convert field name to lower case
  rename_all(tolower) %>% 
  # Convert date
  mutate(date = as.Date(date, format = "%B %d, %Y")) %>% 
  arrange(desc(date)) %>% 
  # Convert fields to categorical variables
  mutate(fighter_1_fighter = as.factor(fighter_1_fighter),
         fighter_2_fighter = as.factor(fighter_2_fighter),
         fighter_1_res = as.factor(fighter_1_res),
         fighter_2_res = as.factor(fighter_2_res),
         weight_class = as.factor(weight_class)) %>% 
  # Adjust percents (handle both NaN and Inf)
  mutate(fighter_1_sig_strike_percent = fighter_1_sig_strike_landed / fighter_1_sig_strike_attempts,
         fighter_1_td_percent = fighter_1_td_landed / fighter_1_td_attempts,
         fighter_2_sig_strike_percent = fighter_2_sig_strike_landed / fighter_2_sig_strike_attempts,
         fighter_2_td_percent = fighter_2_td_landed / fighter_2_td_attempts) %>% 
  # Handle NaN and Inf values (0 attempts = 0 percent)
  mutate(across(contains("percent"), ~if_else(is.nan(.x) | is.infinite(.x), 0, .x))) %>% 
  # Convert control time from mm:ss to total seconds (only if column exists)
  { if ("fighter_1_control" %in% names(.)) {
    mutate(., across(contains("control"), ~{
      if(is.character(.x)) {
        parts <- str_split(.x, ":")
        map_dbl(parts, ~{
          if(length(.x) == 2) as.numeric(.x[1]) * 60 + as.numeric(.x[2])
          else 0
        })
      } else .x
    }))
  } else .
  } %>%
  # Parse method to extract round and time info
  mutate(method_details = method) %>%
  separate(method_details, into = c("method_type", "round_info"), sep = "Round:", extra = "merge", fill = "right") %>%
  mutate(
    method_type = str_trim(method_type),
    # Extract round finished
    round_finished_new = if_else(!is.na(round_info), str_extract(round_info, "\\d+"), NA_character_),
    # Extract time
    time_new = if_else(!is.na(round_info), str_extract(round_info, "\\d+:\\d+"), NA_character_),
    # Extract rounds format (e.g., "5 Rnd (5-5-5-5-5)")
    rounds = str_extract(round_info, "(?<=format:\\s)\\d+")
  ) %>%
  # Use existing round_finished if available, otherwise use extracted
  mutate(round_finished = coalesce(as.character(round_finished), round_finished_new)) %>%
  # Convert to factors
  mutate(
    rounds = as.factor(rounds),
    round_finished = as.factor(round_finished),
    method = as.factor(method_type)
  ) %>%
  select(-method_type, -round_info, -round_finished_new, -time_new) %>%
  # Convert weight_class
  mutate(gender = str_extract(weight_class, "Women")) %>% 
  mutate(gender = if_else(is.na(gender), "Men", gender)) %>% 
  mutate(weight_class_clean = str_extract(weight_class, "[A-Z]\\w+weight")) %>% 
  mutate(weight_class_clean = if_else(is.na(weight_class_clean), "Catchweight", weight_class_clean)) %>% 
  unite("weight_class", c(gender, weight_class_clean)) %>% 
  mutate(weight_class = as.factor(weight_class)) %>% 
  # Convert referee (only if exists)
  { if ("referee" %in% names(.)) {
    mutate(., 
           referee = if_else(is.na(referee), "Missing", referee),
           referee = as.factor(referee))
  } else .
  } %>%
  # Create a fight pk for future feature engineering 
  mutate(row_num = row_number()) %>% 
  arrange(desc(row_num)) %>% 
  mutate(fight_pk = row_number()) %>% 
  arrange(row_num) %>% 
  select(-row_num)

# Fighter 1 data 
fighter_1 <- df %>% 
  select(-fighter_2_fighter, -contains("referee"), -fighter_2_res) %>% 
  rename_all(~str_replace(.x, "fighter_1_", "")) %>% 
  # Create defensive metrics 
  mutate(sig_strikes_avoided = fighter_2_sig_strike_attempts - fighter_2_sig_strike_landed,
         tds_defended = fighter_2_td_attempts - fighter_2_td_landed,
         strikes_avoided = fighter_2_strike_attempts - fighter_2_strike_landed) %>% 
  # Create damage metrics 
  rename(kds_received = fighter_2_kd,
         sig_strikes_received = fighter_2_sig_strike_landed,
         strikes_received = fighter_2_strike_landed,
         tds_received = fighter_2_td_landed) %>% 
  # Rename opponent control if it exists
  { if ("fighter_2_control" %in% names(.)) {
    rename(., opponent_control = fighter_2_control)
  } else .
  } %>%
  # Calculate additional metrics
  mutate(strike_percent = if_else(strike_attempts > 0, strike_landed / strike_attempts, 0),
         sig_reg_mixture = if_else(strike_attempts > 0, sig_strike_attempts / strike_attempts, 0),
         sig_reg_percent = if_else((sig_strike_attempts + strike_attempts) > 0,
                                   (sig_strike_landed + strike_landed) / (sig_strike_attempts + strike_attempts), 0)) %>% 
  # Remove unnecessary columns
  select(-fighter_2_sig_strike_attempts, 
         -fighter_2_sig_strike_percent,
         -fighter_2_strike_attempts,
         -fighter_2_td_attempts,
         -fighter_2_td_percent,
         -fighter_2_sub_attempts,
         -fighter_2_pass,
         -contains("fighter_2_rev")) %>% 
  # Sort the columns - FIXED
  select(sort(names(.)))

# Fighter 2 data
fighter_2 <- df %>% 
  select(-fighter_1_fighter, -contains("referee"), -fighter_1_res) %>% 
  rename_all(~str_replace(.x, "fighter_2_", "")) %>% 
  # Create defensive metrics 
  mutate(sig_strikes_avoided = fighter_1_sig_strike_attempts - fighter_1_sig_strike_landed,
         tds_defended = fighter_1_td_attempts - fighter_1_td_landed,
         strikes_avoided = fighter_1_strike_attempts - fighter_1_strike_landed) %>% 
  # Create damage metrics 
  rename(kds_received = fighter_1_kd,
         sig_strikes_received = fighter_1_sig_strike_landed,
         strikes_received = fighter_1_strike_landed,
         tds_received = fighter_1_td_landed) %>% 
  # Rename opponent control if it exists
  { if ("fighter_1_control" %in% names(.)) {
    rename(., opponent_control = fighter_1_control)
  } else .
  } %>%
  # Calculate additional metrics
  mutate(strike_percent = if_else(strike_attempts > 0, strike_landed / strike_attempts, 0),
         sig_reg_mixture = if_else(strike_attempts > 0, sig_strike_attempts / strike_attempts, 0),
         sig_reg_percent = if_else((sig_strike_attempts + strike_attempts) > 0,
                                   (sig_strike_landed + strike_landed) / (sig_strike_attempts + strike_attempts), 0)) %>% 
  # Remove unnecessary columns
  select(-fighter_1_sig_strike_attempts, 
         -fighter_1_sig_strike_percent,
         -fighter_1_strike_attempts,
         -fighter_1_td_attempts,
         -fighter_1_td_percent,
         -fighter_1_sub_attempts,
         -fighter_1_pass,
         -contains("fighter_1_rev")) %>% 
  # Sort the columns - FIXED
  select(sort(names(.)))

# Combine fighter 1 and fighter 2 data 
fight_data <- bind_rows(fighter_1, fighter_2) %>% arrange(desc(fight_pk))

write_csv(fight_data, here("Data/fight_data.csv"))

cat("✓ Data cleaning complete! Saved to:", here("Data/fight_data.csv"), "\n")
cat("✓ Total rows:", nrow(fight_data), "\n")