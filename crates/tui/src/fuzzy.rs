//! Small fuzzy matcher for the slash-command popup and the model picker.
//!
//! A candidate matches when the query is a case-insensitive subsequence of it.
//! A contiguous substring always outranks a scattered subsequence; within each
//! class, earlier matches, word-boundary starts and tighter matches rank higher.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Match {
    pub score: i32,
    /// Char indices of the candidate that matched, ascending (for highlighting).
    pub indices: Vec<usize>,
}

fn lower(c: char) -> char {
    // Single-char lowercase keeps indices aligned with the original string.
    c.to_lowercase().next().unwrap_or(c)
}

fn is_boundary(chars: &[char], i: usize) -> bool {
    i == 0 || !chars[i - 1].is_alphanumeric()
}

pub fn fuzzy_match(query: &str, candidate: &str) -> Option<Match> {
    let q: Vec<char> = query
        .chars()
        .filter(|c| !c.is_whitespace())
        .map(lower)
        .collect();
    if q.is_empty() {
        return Some(Match {
            score: 0,
            indices: Vec::new(),
        });
    }
    let chars: Vec<char> = candidate.chars().collect();
    let lc: Vec<char> = chars.iter().copied().map(lower).collect();
    if q.len() > lc.len() {
        return None;
    }

    // Best contiguous occurrence: prefer word starts, then earlier ones.
    let mut best_sub: Option<(i32, usize)> = None;
    for start in 0..=lc.len() - q.len() {
        if lc[start..start + q.len()] == q[..] {
            let score = 1000 - start as i32 * 2 + if is_boundary(&chars, start) { 60 } else { 0 }
                - (lc.len() - q.len()) as i32;
            if best_sub.is_none_or(|(s, _)| score > s) {
                best_sub = Some((score, start));
            }
        }
    }
    if let Some((score, start)) = best_sub {
        return Some(Match {
            score,
            indices: (start..start + q.len()).collect(),
        });
    }

    // Greedy subsequence.
    let mut indices = Vec::with_capacity(q.len());
    let mut score = 0i32;
    let mut pos = 0;
    for &qc in &q {
        let found = (pos..lc.len()).find(|&j| lc[j] == qc)?;
        score += 10;
        if is_boundary(&chars, found) {
            score += 8;
        }
        if indices.last().is_some_and(|&p| p + 1 == found) {
            score += 12;
        } else {
            score -= ((found - pos) as i32).min(10);
        }
        indices.push(found);
        pos = found + 1;
    }
    Some(Match { score, indices })
}

/// Items whose `text` matches `query`, best first (ties keep input order).
pub fn filter<T>(query: &str, items: &[T], text: impl Fn(&T) -> String) -> Vec<(usize, Match)> {
    let mut hits: Vec<(usize, Match)> = items
        .iter()
        .enumerate()
        .filter_map(|(i, item)| fuzzy_match(query, &text(item)).map(|m| (i, m)))
        .collect();
    hits.sort_by(|a, b| b.1.score.cmp(&a.1.score).then(a.0.cmp(&b.0)));
    hits
}

#[cfg(test)]
mod tests {
    use super::*;

    fn order(query: &str, items: &[&str]) -> Vec<usize> {
        filter(query, items, |s| s.to_string())
            .into_iter()
            .map(|(i, _)| i)
            .collect()
    }

    #[test]
    fn empty_query_matches_everything_in_original_order() {
        assert_eq!(order("", &["b", "a", "c"]), [0, 1, 2]);
    }

    #[test]
    fn subsequence_match_is_case_insensitive_and_reports_indices() {
        let m = fuzzy_match("SNT", "claude-sonnet-5").unwrap();
        assert_eq!(m.indices, [7, 9, 12]);
        assert!(fuzzy_match("xyz", "claude-sonnet-5").is_none());
        // Query longer than the candidate cannot match.
        assert!(fuzzy_match("abcdef", "abc").is_none());
        // Order matters: "tn" is not a subsequence of "snt" reversed.
        assert!(fuzzy_match("ts", "snt").is_none());
    }

    #[test]
    fn contiguous_substring_outranks_scattered_subsequence() {
        let items = ["claude-haiku-4-5", "claude-sonnet-5-5", "xs-o-n-net"];
        // "sonnet" is contiguous in #1 and only scattered in #2.
        assert_eq!(order("sonnet", &items)[0], 1);
        assert_eq!(order("sonnet", &items), [1, 2]);
    }

    #[test]
    fn prefix_and_word_start_rank_above_mid_word() {
        let items = ["bimodal", "model", "x-model"];
        assert_eq!(order("mod", &items), [1, 2, 0]);
    }

    #[test]
    fn whitespace_in_the_query_is_ignored() {
        assert!(fuzzy_match("son net", "sonnet").is_some());
        assert_eq!(fuzzy_match("   ", "x").unwrap().indices.len(), 0);
    }

    #[test]
    fn unicode_candidates_keep_char_indices() {
        let m = fuzzy_match("é", "café").unwrap();
        assert_eq!(m.indices, [3]);
    }
}
