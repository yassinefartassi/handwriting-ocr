# wordlist_en.txt

The 100,000 most frequent English words (letters and apostrophes only), with their frequency
per million words, exported from [wordfreq](https://github.com/rspeer/wordfreq) 3.1.1 by Robyn Speer.

wordfreq's data is redistributed under the
[Creative Commons Attribution-ShareAlike 4.0](https://creativecommons.org/licenses/by-sa/4.0/) licence,
so this file is too. wordfreq is built from Google Books Ngrams, Wikipedia, OpenSubtitles (with attribution
to OpenSubtitles), the SUBTLEX word lists by Marc Brysbaert et al. (freely available at
http://crr.ugent.be/programs-data/subtitle-frequencies), ParaCrawl, Reddit, Twitter and other sources
listed in wordfreq's README.

`python/correct.py` merges the top N words of this list with the words of the IAM *train* transcriptions
into `model/lexicon.txt`, and picks N on the validation lines.
