package org.yassine.ocr.recognition;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Dictionary-based word correction, scored by the model's own probabilities (port of python/correct.py).
 *
 * For every word the model read:
 *   1. find dictionary words within maxDistance edits of it        (SymSpell "deletes" index)
 *   2. score each one with the CTC log-probability of that word over the columns the word came from
 *   3. score += bonus + prior * ln(count) if it is a dictionary word
 *   4. keep the best one; the original reading is always a candidate, so unknown names can still win
 */
public final class WordCorrector {

    public record Settings(int maxDistance, double bonus, double prior, boolean keepKnown) {}

    public record Change(String read, String corrected) {}

    public record Result(String text, List<Change> changes) {}

    /** punctuation | the word itself (letters, optional apostrophe part) | punctuation */
    private static final Pattern WORD = Pattern.compile("^([^A-Za-z]*)([A-Za-z]+(?:'[A-Za-z]+)?)([^A-Za-z]*)$");

    /** "wMy": a capital right after a small letter is usually a misread quote or mark, not a word to fix. */
    private static final Pattern MIXED = Pattern.compile("[a-z][A-Z]");

    private final String charset;
    private final int blank;
    private final Settings settings;
    private final Map<String, Integer> lexicon;

    /**
     * The "deletes" index, compact: for every dictionary word and every string reachable from it by deleting
     * up to maxDistance letters, one long = 44-bit fingerprint of that string | 20-bit word number. Sorted,
     * so all words sharing a string are found by binary search. (~35 MB for 100k words instead of ~390 MB
     * as a HashMap.) A fingerprint collision can only add a candidate, and every candidate is then checked
     * with a real edit distance, so it can never give a wrong answer.
     */
    private final String[] words;
    private final long[] index;
    private static final int ID_BITS = 20;

    public WordCorrector(String charset, int blank, Settings settings, Map<String, Integer> lexicon) {
        this.charset = charset;
        this.blank = blank;
        this.settings = settings;
        this.lexicon = lexicon;
        if (lexicon.size() >= (1 << ID_BITS)) {
            throw new IllegalArgumentException("dictionary too large: " + lexicon.size() + " words");
        }
        this.words = lexicon.keySet().toArray(String[]::new);
        long[] entries = new long[words.length * 8];
        int n = 0;
        for (int id = 0; id < words.length; id++) {
            for (String d : deletes(words[id], settings.maxDistance())) {
                if (n == entries.length) entries = java.util.Arrays.copyOf(entries, n * 2);
                entries[n++] = (fingerprint(d) << ID_BITS) | id;
            }
        }
        this.index = java.util.Arrays.copyOf(entries, n);
        java.util.Arrays.sort(this.index);
    }

    /** 44-bit FNV-1a hash of a string. */
    static long fingerprint(String s) {
        long h = 0xcbf29ce484222325L;
        for (int i = 0; i < s.length(); i++) {
            h ^= s.charAt(i);
            h *= 0x100000001b3L;
        }
        return h >>> (64 - 44);
    }

    /** model/lexicon.txt: one "word<TAB>count" per line, written by correct.py from the train transcriptions. */
    public static Map<String, Integer> loadLexicon(Path file) throws IOException {
        Map<String, Integer> lexicon = new HashMap<>();
        for (String line : Files.readAllLines(file)) {
            int tab = line.indexOf('\t');
            if (tab > 0) {
                lexicon.put(line.substring(0, tab), Integer.parseInt(line.substring(tab + 1).trim()));
            }
        }
        return lexicon;
    }

    public int size() {
        return lexicon.size();
    }

    /** logProbs[t][k] for the first `steps` real columns. */
    public Result correct(float[][] logProbs, int steps) {
        StringBuilder text = new StringBuilder();
        List<Change> changes = new ArrayList<>();
        for (Token token : tokens(logProbs, steps)) {
            String chosen = token.space() ? token.text() : best(token, logProbs);
            if (!chosen.equals(token.text())) {
                changes.add(new Change(token.text(), chosen));
            }
            text.append(chosen);
        }
        return new Result(text.toString(), changes);
    }

    // ------------------------------------------------------------------ choosing a word

    private String best(Token token, float[][] logProbs) {
        Matcher m = WORD.matcher(token.text());
        if (!m.matches()) {
            return token.text();                        // numbers, lone punctuation: leave as read
        }
        String pre = m.group(1), core = m.group(2), post = m.group(3);
        if (MIXED.matcher(core).find()) {
            return token.text();
        }
        if (settings.keepKnown() && lexicon.containsKey(core.toLowerCase())) {
            return token.text();
        }
        TreeSet<String> options = new TreeSet<>(candidates(core.toLowerCase()));   // sorted, like Python
        options.add(core.toLowerCase());

        String bestText = token.text();
        double bestScore = Double.NEGATIVE_INFINITY;
        for (String option : options) {
            String full = pre + matchCase(option, core) + post;
            double score = logLikelihood(logProbs, token.from(), token.to(), labels(full), blank);
            int count = lexicon.getOrDefault(option, 0);
            if (count > 0) {
                score += settings.bonus() + settings.prior() * Math.log(count);
            }
            if (score > bestScore) {                   // strictly greater: first best wins, like Python's max()
                bestScore = score;
                bestText = full;
            }
        }
        return bestText;
    }

    /** Two words within distance d share a string reachable by <= d deletions from both. */
    List<String> candidates(String word) {
        Set<Integer> found = new HashSet<>();
        for (String d : deletes(word, settings.maxDistance())) {
            long key = fingerprint(d);
            int i = lowerBound(key << ID_BITS);
            while (i < index.length && (index[i] >>> ID_BITS) == key) {
                found.add((int) (index[i] & ((1 << ID_BITS) - 1)));
                i++;
            }
        }
        List<String> close = new ArrayList<>();
        for (int id : found) {
            if (editDistance(words[id], word) <= settings.maxDistance()) {   // the index over-generates
                close.add(words[id]);
            }
        }
        return close;
    }

    /** First position in the sorted index whose value is >= v. */
    private int lowerBound(long v) {
        int lo = 0, hi = index.length;
        while (lo < hi) {
            int mid = (lo + hi) >>> 1;
            if (index[mid] < v) lo = mid + 1; else hi = mid;
        }
        return lo;
    }

    static Set<String> deletes(String word, int depth) {
        Set<String> out = new HashSet<>(Set.of(word));
        Set<String> frontier = Set.of(word);
        for (int level = 0; level < depth; level++) {
            Set<String> next = new HashSet<>();
            for (String w : frontier) {
                for (int i = 0; i < w.length(); i++) {
                    next.add(w.substring(0, i) + w.substring(i + 1));
                }
            }
            out.addAll(next);
            frontier = next;
        }
        return out;
    }

    static int editDistance(String a, String b) {
        int[] previous = new int[b.length() + 1];
        for (int j = 0; j <= b.length(); j++) {
            previous[j] = j;
        }
        for (int i = 1; i <= a.length(); i++) {
            int[] current = new int[b.length() + 1];
            current[0] = i;
            for (int j = 1; j <= b.length(); j++) {
                int substitute = previous[j - 1] + (a.charAt(i - 1) == b.charAt(j - 1) ? 0 : 1);
                current[j] = Math.min(Math.min(previous[j] + 1, current[j - 1] + 1), substitute);
            }
            previous = current;
        }
        return previous[b.length()];
    }

    static String matchCase(String candidate, String original) {
        if (original.length() > 1 && original.equals(original.toUpperCase())) {
            return candidate.toUpperCase();
        }
        if (Character.isUpperCase(original.charAt(0))) {
            return Character.toUpperCase(candidate.charAt(0)) + candidate.substring(1);
        }
        return candidate;
    }

    private int[] labels(String text) {
        int[] labels = new int[text.length()];
        for (int i = 0; i < text.length(); i++) {
            labels[i] = charset.indexOf(text.charAt(i)) + 1;   // class 0 is the blank
        }
        return labels;
    }

    // ------------------------------------------------------------------ CTC

    /**
     * log P(labels | columns from..to-1): the sum over every alignment, e.g. "ab" over 3 columns =
     * ab- , a-b , -ab , aab , abb ... computed with the forward algorithm on blank-separated labels
     * (- a - b -). The same quantity the CTC training loss minimises. -infinity if the word cannot fit.
     */
    static double logLikelihood(float[][] logProbs, int from, int to, int[] labels, int blank) {
        int states = 2 * labels.length + 1;
        int[] ext = new int[states];
        for (int s = 0; s < states; s++) {
            ext[s] = s % 2 == 0 ? blank : labels[s / 2];
        }
        double[] alpha = new double[states];
        java.util.Arrays.fill(alpha, Double.NEGATIVE_INFINITY);
        alpha[0] = logProbs[from][ext[0]];
        if (states > 1) {
            alpha[1] = logProbs[from][ext[1]];
        }
        for (int t = from + 1; t < to; t++) {
            double[] next = new double[states];
            for (int s = 0; s < states; s++) {
                double sum = alpha[s];
                if (s >= 1) {
                    sum = logAdd(sum, alpha[s - 1]);
                }
                if (s >= 2 && ext[s] != blank && ext[s] != ext[s - 2]) {
                    sum = logAdd(sum, alpha[s - 2]);              // skip the blank between two different labels
                }
                next[s] = sum + logProbs[t][ext[s]];
            }
            alpha = next;
        }
        return states > 1 ? logAdd(alpha[states - 1], alpha[states - 2]) : alpha[0];
    }

    static double logAdd(double a, double b) {
        if (a == Double.NEGATIVE_INFINITY) return b;
        if (b == Double.NEGATIVE_INFINITY) return a;
        double max = Math.max(a, b);
        return max + Math.log1p(Math.exp(-Math.abs(a - b)));
    }

    // ------------------------------------------------------------------ words with their columns

    /** text, and the columns [from, to) it was read from. A word owns every column between the spaces around it. */
    record Token(String text, int from, int to, boolean space) {}

    List<Token> tokens(float[][] logProbs, int steps) {
        int columns = Math.min(steps, logProbs.length);
        List<Character> symbols = new ArrayList<>();
        List<int[]> spans = new ArrayList<>();      // first and last column of each emitted character
        int previous = blank;
        for (int t = 0; t < columns; t++) {
            int best = CtcDecoder.argmax(logProbs[t]);
            if (best != blank && best != previous) {
                symbols.add(charset.charAt(best - 1));
                spans.add(new int[]{t, t});
            } else if (best != blank) {
                spans.get(spans.size() - 1)[1] = t;
            }
            previous = best;
        }

        List<Token> tokens = new ArrayList<>();
        int i = 0;
        while (i < symbols.size()) {
            boolean space = symbols.get(i) == ' ';
            int j = i;
            StringBuilder text = new StringBuilder();
            while (j < symbols.size() && (symbols.get(j) == ' ') == space) {
                text.append(symbols.get(j));
                j++;
            }
            tokens.add(new Token(text.toString(), spans.get(i)[0], spans.get(j - 1)[1] + 1, space));
            i = j;
        }
        for (int k = 0; k < tokens.size(); k++) {
            Token token = tokens.get(k);
            if (!token.space()) {
                int from = k > 0 ? tokens.get(k - 1).to() : 0;
                int to = k + 1 < tokens.size() ? tokens.get(k + 1).from() : columns;
                tokens.set(k, new Token(token.text(), from, to, false));
            }
        }
        return tokens;
    }
}
