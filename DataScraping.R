library(rvest)
library(tidyverse)
library(progress)
library(here)

# Scraping Functions --------------------------------------------------------

scrape_cards <- function(link){
  link %>% 
    read_html() %>% 
    html_nodes(".b-link_style_black") %>% 
    html_attr("href") %>% 
    tibble("cards" = .)
}

scrape_dates <- function(link){
  link %>% 
    read_html() %>% 
    html_node(".b-list__box-list-item:nth-child(1)") %>% 
    html_text() %>% 
    tibble("fight_date" = .) %>% 
    separate(fight_date, into = c("key", "value"), sep = ":") %>% 
    select(date = value) %>% 
    mutate(date = str_replace_all(date, "\n", "")) %>% 
    mutate(date = str_trim(date))
}

scrape_fights <- function(link){
  link %>% 
    read_html() %>% 
    html_nodes("a") %>% 
    html_attr("href") %>% 
    tibble(fights = .) %>% 
    filter(str_detect(fights, "fight-details"))
}

scrape_fight_summary_data <- function(link){
  if (!startsWith(link, "http")) link <- paste0("https://ufcstats.com", link)
  html <- fetch_html(link)
  
  # Fighter names from header (clean)
  f_names <- rvest::html_elements(html, ".b-fight-details__person .b-link") |> rvest::html_text2()
  f_names <- f_names[seq_len(min(2, length(f_names)))]
  if (length(f_names) < 2) f_names <- c(NA_character_, NA_character_)
  
  # First totals table on page
  tbls <- rvest::html_elements(html, "table.b-fight-details__table")
  if (length(tbls) == 0) return(NULL)
  
  df_raw <- tbls[[1]] |>
    rvest::html_table(trim = TRUE, fill = TRUE) |>
    tibble::as_tibble(.name_repair = "unique")
  
  # NEW: Handle single-row format where both fighters are in one row
  if (nrow(df_raw) == 1) {
    # Split each column by newline to separate the two fighters
    df_split <- df_raw %>%
      mutate(across(everything(), ~str_split(.x, "\n"))) %>%
      mutate(across(everything(), ~map(.x, str_trim))) %>%
      mutate(across(everything(), ~map(.x, ~.x[.x != ""])))
    
    # Create two separate rows
    row1_data <- map(df_split, ~.x[[1]][1])
    row2_data <- map(df_split, ~.x[[1]][2])
    
    df_raw <- bind_rows(
      as_tibble(row1_data),
      as_tibble(row2_data)
    )
  }
  
  # Need at least two rows (one per fighter)
  if (!is.data.frame(df_raw) || nrow(df_raw) < 2) return(NULL)
  
  # Take first 11 columns by position; assign standard names
  take_n <- min(11, ncol(df_raw))
  df <- df_raw[, seq_len(take_n), drop = FALSE]
  std <- c("Fighter","KD","Sig_Strike","Sig_Strike_Percent","Total_Strikes",
           "TD","TD_Percent","Sub_Attempts","Pass","Rev","Control")
  names(df) <- std[seq_len(take_n)]
  
  # First two rows = fighter_1 / fighter_2
  r1 <- df[1, , drop = FALSE]
  r2 <- df[2, , drop = FALSE]
  
  `%||%` <- function(x, y) if (is.null(x) || is.na(x) || x == "") y else x
  grab_xy <- function(x){
    x <- as.character(x)
    landed   <- suppressWarnings(as.numeric(stringr::str_extract(x, "^[0-9]+")))
    attempts <- suppressWarnings(as.numeric(stringr::str_extract(x, "(?<= of )\\d+")))
    list(Landed = landed, Attempts = attempts)
  }
  
  parse_row <- function(row_df, name_override){
    v <- lapply(row_df, function(col) if (is.null(col)) NA_character_ else as.character(col))
    ss <- if ("Sig_Strike"   %in% names(row_df)) grab_xy(v[["Sig_Strike"]])    else list(Landed=NA,Attempts=NA)
    ts <- if ("Total_Strikes"%in% names(row_df)) grab_xy(v[["Total_Strikes"]]) else list(Landed=NA,Attempts=NA)
    td <- if ("TD"           %in% names(row_df)) grab_xy(v[["TD"]])            else list(Landed=NA,Attempts=NA)
    tibble::tibble(
      Fighter               = name_override %||% v[["Fighter"]],
      KD                    = suppressWarnings(as.numeric(v[["KD"]])),
      Sig_Strike_Landed     = ss$Landed,
      Sig_Strike_Attempts   = ss$Attempts,
      Sig_Strike_Percent    = suppressWarnings(as.numeric(stringr::str_remove(v[["Sig_Strike_Percent"]], "%"))/100),
      Strike_Landed         = ts$Landed,
      Strike_Attempts       = ts$Attempts,
      TD_Landed             = td$Landed,
      TD_Attempts           = td$Attempts,
      TD_Percent            = suppressWarnings(as.numeric(stringr::str_remove(v[["TD_Percent"]], "%"))/100),
      Sub_Attempts          = suppressWarnings(as.numeric(v[["Sub_Attempts"]])),
      Pass                  = suppressWarnings(as.numeric(v[["Pass"]])),
      Rev                   = suppressWarnings(as.numeric(v[["Rev"]])),
      Control               = v[["Control"]]  # keep mm:ss as character
    )
  }
  
  row1 <- parse_row(r1, f_names[1]); names(row1) <- paste0("fighter_1_", names(row1))
  row2 <- parse_row(r2, f_names[2]); names(row2) <- paste0("fighter_2_", names(row2))
  summary_data <- dplyr::bind_cols(row1, row2)
  
  # Details (method / round / time / weight class)
  details_raw <- rvest::html_elements(html, ".b-fight-details__text") |> rvest::html_text2()
  fight_details <- tibble::tibble(value = details_raw) |>
    dplyr::mutate(value = stringr::str_squish(value)) |>
    tidyr::separate(value, into = c("feature","val"), sep = ":", extra = "merge") |>
    dplyr::mutate(val = stringr::str_trim(val)) |>
    dplyr::filter(val != "") |>
    dplyr::distinct(feature, .keep_all = TRUE) |>
    tidyr::pivot_wider(names_from = feature, values_from = val) |>
    dplyr::rename_with(~ stringr::str_replace_all(., "\\s|/", "_") %>% tolower()) |>
    dplyr::mutate(
      fighter_1_res = rvest::html_element(html, ".b-fight-details__persons") %>% rvest::html_text2() %>% stringr::str_extract("[WL]"),
      fighter_2_res = dplyr::case_when(fighter_1_res == "L" ~ "W", fighter_1_res == "W" ~ "L", TRUE ~ "D"),
      weight_class  = rvest::html_element(html, ".b-fight-details__fight-title") %>% rvest::html_text2() %>% stringr::str_squish()
    )
  
  dplyr::bind_cols(summary_data, fight_details)
}





# Scraping for ML ------------------------------------------------------------
scrape_round_data <- function(link){
  
  html <- read_html(link)
  
  table_df <- html %>% html_nodes("table")
  
  round_data <- table_df[2] %>% 
    html_table(trim = TRUE, fill = TRUE) %>% 
    do.call("rbind", .) %>% 
    as_tibble(.name_repair = "unique") %>% 
    rename("Fighter" = 1, "KD" = 2, "Sig_Strike" = 3, "Sig_Strike_Percent" = 4, "Total_Strikes" = 5,
           "TD" = 6, "TD_Percent" = 7, "Sub_Attempts" = 8, "Pass" = 9, "Rev" = 10) %>% 
    pivot_longer(everything(), names_to = "key", values_to = "value") %>% 
    separate(value, into = c("fighter_1", "fighter_2"), sep = " ", extra = "merge") %>% 
    mutate(across(everything(), ~str_replace_all(.x, "\n", ""))) %>% 
    mutate(across(everything(), str_trim)) %>% 
    pivot_wider(names_from = key, values_from = c(fighter_1, fighter_2)) %>% 
    separate(fighter_1_Sig_Strike, into = c("fighter_1_Sig_Strike_Landed", "fighter_1_Sig_Strike_Attempts"),
             sep = " of ", extra = "merge") %>% 
    separate(fighter_2_Sig_Strike, into = c("fighter_2_Sig_Strike_Landed", "fighter_2_Sig_Strike_Attempts"),
             sep = " of ", extra = "merge") %>% 
    separate(fighter_1_Total_Strikes, into = c("fighter_1_Strike_Landed", "fighter_1_Strike_Attempts"),
             sep = " of ", extra = "merge") %>% 
    separate(fighter_2_Total_Strikes, into = c("fighter_2_Strike_Landed", "fighter_2_Strike_Attempts"),
             sep = " of ", extra = "merge") %>% 
    separate(fighter_1_TD, into = c("fighter_1_TD_Landed", "fighter_1_TD_Attempts"),
             sep = " of ", extra = "merge") %>% 
    separate(fighter_2_TD, into = c("fighter_2_TD_Landed", "fighter_2_TD_Attempts"),
             sep = " of ", extra = "merge") %>% 
    mutate(across(contains("Percent"), ~0.01 * as.numeric(str_replace(.x, "%", "")))) %>% 
    mutate(across(-contains("Fighter", ignore.case = FALSE), as.numeric))
  
  fight_details <- html %>% 
    html_nodes(xpath = '//*[contains(concat( " ", @class, " " ), concat( " ", "b-fight-details__text", " " )) and (((count(preceding-sibling::*) + 1) = 1) and parent::*)]//i') %>% 
    html_text() %>% 
    as_tibble() %>% 
    mutate(value = str_replace_all(value, "\n", "")) %>% 
    mutate(value = str_trim(value, side = "both")) %>% 
    separate(value, into = c("feature", "value"), sep = ":", extra = "merge") %>% 
    mutate(value = str_trim(value)) %>% 
    replace_na(list(value = "")) %>% 
    group_by(feature) %>% 
    filter(value != "") %>% 
    ungroup() %>% 
    pivot_wider(names_from = feature, values_from = value) %>% 
    rename_with(~str_replace(.x, "\\s|/", "_") %>% tolower()) %>% 
    cbind(
      html %>% 
        html_node(".b-fight-details__persons") %>% 
        html_text() %>% 
        str_extract("[:upper:]{1}") %>% 
        tibble("fighter_1_res" = .)) %>% 
    mutate(fighter_2_res = case_when(
      fighter_1_res == "L" ~ "W",
      fighter_1_res == "W" ~ "L",
      TRUE ~ "D"
    )) %>% 
    rename("round_finished" = "round") %>% 
    cbind(
      html %>% 
        html_nodes(".b-fight-details__fight-title") %>% 
        html_text() %>% 
        str_replace_all("\n", "") %>% 
        str_trim() %>% 
        tibble(weight_class = .))
  
  round_data <- cbind(round_data, fight_details)
  round_data %>% as_tibble()
}


# Data Scraping --------------------------------------------------------------

csv_path <- here("Data", "fight_data_raw.csv")
scraped_cards <- if (file.exists(csv_path)) read_csv(csv_path, 
                                                     show_col_types = FALSE) else NULL

# Build card/fight list
UFC <- tibble(UFC_Page = "http://ufcstats.com/statistics/events/completed?page=all") %>% 
  mutate(cards = map(UFC_Page, scrape_cards)) %>% unnest(cards) %>% 
  mutate(dates = map(cards, scrape_dates)) %>% unnest(dates) %>% 
  mutate(fights = map(cards, scrape_fights)) %>% unnest(fights)

UFC <- UFC %>%
  mutate(fights = sub("^http://", "https://", fights))

# --- 1) Define a resilient HTML fetcher ---
library(httr2)
library(rvest)
library(xml2)

fetch_html <- function(url){
  request(url) |>
    req_user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36") |>
    req_headers("Accept-Language" = "en-US,en;q=0.9", "Referer" = "https://ufcstats.com/") |>
    req_retry(max_tries = 3, backoff = ~ runif(1, 0.4, 1.2) * 2^..attempt) |>
    req_perform() |>
    resp_body_string() |>
    read_html()
}
# Progress bar
pb <- progress_bar$new(
  total = nrow(UFC),
  format = "  downloading [:bar] :percent ETA: :eta (:current/:total)",
  clear = FALSE, width = 60, show_after = 0
)

safe_scrape <- safely(scrape_fight_summary_data)

# Scrape each fight with visible progress
UFC_Data <- UFC %>% 
  mutate(fight_data = map(fights, function(u) {
    pb$tick(); flush.console()
    safe_scrape(u)
  })) %>%
  # Pull the "result" out of safely(), drop NULLs (failed scrapes)
  mutate(fight_data = map(fight_data, "result")) %>%
  filter(!map_lgl(fight_data, is.null))

# Unnest the scraped data and finish
new_data <- UFC_Data %>%
  unnest(fight_data) %>%
  filter(row_number() %% 2 != 0) %>%
  # Only coerce round_finished if it exists
  mutate(round_finished = if ("round_finished" %in% names(.)) as.numeric(round_finished) else NA_real_) %>%
  distinct()

# Append to prior file if present; else just write new
# Append to prior file if present; else just write new
final_data <- if (!is.null(scraped_cards)) {
  
  coerce_cols <- function(df) {
    df %>%
      # only mutate if the column exists (avoids errors)
      { if ("time" %in% names(.)) mutate(., time = as.character(time)) else . } %>%
      { if ("round_finished" %in% names(.)) mutate(., round_finished = suppressWarnings(as.numeric(round_finished))) else . }
  }
  
  scraped_cards_clean <- coerce_cols(scraped_cards)
  new_data_clean      <- coerce_cols(new_data)
  
  bind_rows(scraped_cards_clean, new_data_clean)
  
} else {
  new_data
}


write_csv(final_data, csv_path)







