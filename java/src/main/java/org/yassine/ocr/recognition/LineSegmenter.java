package org.yassine.ocr.recognition;

import java.awt.image.BufferedImage;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Cuts a photo of a handwritten page into single lines, without any trained model:
 *
 *   1. resize    : longest side between MIN_SIZE and WORK_SIZE pixels (lines end up ~50-120 px tall; the model uses 64)
 *   2. flatten   : divide by an estimate of the paper brightness, so shadows and uneven light become white paper
 *   3. ink       : Otsu threshold -> ink pixels
 *   4. deskew    : try angles in -8..8 degrees; the right one makes the rows of ink sharpest (max sum of squares)
 *   4b. ruling   : erase long thin straight strokes (notebook lines, margin), keeping where letters cross them
 *   5. pieces    : connected components of ink; drop specks, page borders and huge blobs
 *   6. lines     : horizontal profile of ink -> bands; bands about twice too tall are split at their weakest row
 *   7. crops     : each piece joins the band its centre is in; every line image keeps ONLY its own pieces
 *                  (neighbouring descenders/ascenders are painted white), like the tight IAM line images.
 *
 * Works for one column of roughly horizontal lines, on plain or ruled paper.
 */
public final class LineSegmenter {

    static final int WORK_SIZE = 2000;
    static final int MIN_SIZE = 1200;
    private static final int WHITE = 255;

    public record Point(int x, int y) {}

    /** One line: the image to read, and its outline in the ORIGINAL photo (4 corners, clockwise from top-left). */
    public record Line(BufferedImage image, List<Point> corners) {}

    public record Result(List<Line> lines, double skewDegrees) {}

    public Result segment(BufferedImage photo) {
        // 1. resize: big photos down, small ones up (thin strokes of a tiny image would not survive the clean-up).
        //    Pillow-style bilinear, which averages over the whole area when shrinking.
        int longest = Math.max(photo.getWidth(), photo.getHeight());
        double target = longest > WORK_SIZE ? WORK_SIZE : longest < MIN_SIZE ? MIN_SIZE : longest;
        int w = Math.max(1, (int) Math.round(photo.getWidth() * target / longest));
        int h = Math.max(1, (int) Math.round(photo.getHeight() * target / longest));
        int[] gray = LinePreprocessor.toGray(photo);
        if (w != photo.getWidth() || h != photo.getHeight()) {
            gray = PillowResize.bilinear(gray, photo.getWidth(), photo.getHeight(), w, h);
        }
        double scale = photo.getWidth() / (double) w;          // work pixels -> photo pixels

        // 2-3. flatten + ink
        int[] flat = flatten(gray, w, h);
        int threshold = inkThreshold(flat);

        // 4. deskew, measured on handwriting only (page edges and desk would dominate otherwise)
        Components before = Components.find(flat, w, h, threshold);
        boolean[] handwriting = before.filter(w, h);
        double skew = estimateSkew(before, handwriting, w, h);
        boolean[] background = before.background(w, h);
        for (int i = 0; i < flat.length; i++) {               // desk and page edges -> paper, BEFORE rotating:
            int label = before.labels[i];                      // afterwards they no longer touch the photo's edge
            if (label > 0 && background[label]) flat[i] = WHITE;
        }
        int[] page = Math.abs(skew) < 0.1 ? flat : rotate(flat, w, h, skew);
        removeRuling(page, w, h, threshold);                 // notebook lines and margin, now straight

        // 5. pieces
        Components comps = Math.abs(skew) < 0.1 ? before : Components.find(page, w, h, threshold);
        boolean[] keep = comps.filter(w, h);
        int medianHeight = comps.medianHeight(keep);
        if (medianHeight == 0) {
            return new Result(List.of(), skew);
        }

        // 6. bands from the profile of kept ink
        double[] profile = new double[h];
        for (int i = 0; i < page.length; i++) {
            int label = comps.labels[i];
            if (label > 0 && keep[label]) {
                profile[i / w]++;
            }
        }
        List<int[]> bands = bands(smooth(profile, Math.max(1, medianHeight / 3)), medianHeight);

        // 7. pieces -> lines. Big pieces (letters, words) decide where a line is; small ones (dots, commas,
        //    specks) only join a line if they sit right next to its writing, so stray specks can't stretch a box.
        int medianArea = comps.medianArea(keep);
        int[] lineOf = new int[comps.count + 1];
        Arrays.fill(lineOf, -1);
        int[][] boxes = new int[bands.size()][];            // x0, y0, x1, y1 of each line's pieces
        long[] ink = new long[bands.size()];
        for (int pass = 0; pass < 2; pass++) {
            for (int c = 1; c <= comps.count; c++) {
                if (!keep[c] || (comps.area[c] >= medianArea / 4) != (pass == 0)) continue;
                int band = nearestBand(bands, (comps.y0[c] + comps.y1[c]) / 2);
                int[] box = boxes[band];
                if (pass == 1 && (box == null
                        || comps.x1[c] < box[0] - medianHeight || comps.x0[c] > box[2] + medianHeight
                        || comps.y1[c] < box[1] - medianHeight / 2 || comps.y0[c] > box[3] + medianHeight / 2)) {
                    continue;                                   // a speck away from any writing
                }
                lineOf[c] = band;
                boxes[band] = box == null
                        ? new int[]{comps.x0[c], comps.y0[c], comps.x1[c], comps.y1[c]}
                        : new int[]{Math.min(box[0], comps.x0[c]), Math.min(box[1], comps.y0[c]),
                                    Math.max(box[2], comps.x1[c]), Math.max(box[3], comps.y1[c])};
                ink[band] += comps.area[c];
            }
        }
        long typicalInk = median(Arrays.stream(ink).filter(v -> v > 0).toArray());

        List<Line> lines = new ArrayList<>();
        int margin = Math.max(4, medianHeight / 3);
        for (int b = 0; b < bands.size(); b++) {
            if (boxes[b] == null || ink[b] < typicalInk / 10) continue;      // a stray mark, not a line
            int x0 = Math.max(0, boxes[b][0] - margin), y0 = Math.max(0, boxes[b][1] - margin);
            int x1 = Math.min(w - 1, boxes[b][2] + margin), y1 = Math.min(h - 1, boxes[b][3] + margin);
            lines.add(new Line(crop(page, comps.labels, lineOf, b, w, x0, y0, x1, y1),
                    corners(x0, y0, x1, y1, w, h, skew, scale)));
        }
        return new Result(lines, skew);
    }

    // ------------------------------------------------------------------ 2-3. flatten + ink

    /** Paper brightness = brightest value around each block (ink is darker), smoothed; pixel / paper * 255. */
    static int[] flatten(int[] gray, int w, int h) {
        int block = Math.max(8, Math.max(w, h) / 100);
        int bw = (w + block - 1) / block, bh = (h + block - 1) / block;
        double[] bright = new double[bw * bh];
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int i = (y / block) * bw + x / block;
                bright[i] = Math.max(bright[i], gray[y * w + x]);
            }
        }
        bright = boxBlur(maxFilter(bright, bw, bh), bw, bh);
        bright = boxBlur(bright, bw, bh);

        int[] out = new int[w * h];
        for (int y = 0; y < h; y++) {
            double gy = Math.min(bh - 1, Math.max(0, (y + 0.5) / block - 0.5));
            for (int x = 0; x < w; x++) {
                double gx = Math.min(bw - 1, Math.max(0, (x + 0.5) / block - 0.5));
                double paper = Math.max(1, bilinear(bright, bw, bh, gx, gy));
                out[y * w + x] = (int) Math.min(WHITE, Math.round(gray[y * w + x] * 255.0 / paper));
            }
        }
        return out;
    }

    private static double[] maxFilter(double[] v, int w, int h) {
        double[] out = new double[v.length];
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                double m = 0;
                for (int dy = -1; dy <= 1; dy++) {
                    for (int dx = -1; dx <= 1; dx++) {
                        int yy = y + dy, xx = x + dx;
                        if (yy >= 0 && yy < h && xx >= 0 && xx < w) m = Math.max(m, v[yy * w + xx]);
                    }
                }
                out[y * w + x] = m;
            }
        }
        return out;
    }

    private static double[] boxBlur(double[] v, int w, int h) {
        double[] out = new double[v.length];
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                double s = 0;
                int n = 0;
                for (int dy = -1; dy <= 1; dy++) {
                    for (int dx = -1; dx <= 1; dx++) {
                        int yy = y + dy, xx = x + dx;
                        if (yy >= 0 && yy < h && xx >= 0 && xx < w) { s += v[yy * w + xx]; n++; }
                    }
                }
                out[y * w + x] = s / n;
            }
        }
        return out;
    }

    private static double bilinear(double[] v, int w, int h, double x, double y) {
        int x0 = (int) x, y0 = (int) y;
        int x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1);
        double fx = x - x0, fy = y - y0;
        return v[y0 * w + x0] * (1 - fx) * (1 - fy) + v[y0 * w + x1] * fx * (1 - fy)
                + v[y1 * w + x0] * (1 - fx) * fy + v[y1 * w + x1] * fx * fy;
    }

    /** Otsu's threshold (best split of the histogram into two groups), kept well below white paper. */
    static int inkThreshold(int[] flat) {
        long[] hist = new long[256];
        for (int v : flat) hist[v]++;
        long total = flat.length, sumAll = 0;
        for (int i = 0; i < 256; i++) sumAll += i * hist[i];
        long countLow = 0, sumLow = 0;
        double best = -1;
        int threshold = 128;
        for (int t = 0; t < 256; t++) {
            countLow += hist[t];
            sumLow += t * hist[t];
            long countHigh = total - countLow;
            if (countLow == 0 || countHigh == 0) continue;
            double meanLow = (double) sumLow / countLow, meanHigh = (double) (sumAll - sumLow) / countHigh;
            double between = (double) countLow * countHigh * (meanLow - meanHigh) * (meanLow - meanHigh);
            if (between > best) { best = between; threshold = t; }
        }
        return Math.min(threshold, 200);
    }

    // ------------------------------------------------------------------ 4. deskew

    static double estimateSkew(Components comps, boolean[] keep, int w, int h) {
        List<int[]> ink = new ArrayList<>();
        long count = 0;
        for (int i = 1; i <= comps.count; i++) if (keep[i]) count += comps.area[i];
        int step = count > 150_000 ? (int) Math.ceil(Math.sqrt(count / 150_000.0)) : 1;
        for (int y = 0; y < h; y += step) {
            for (int x = 0; x < w; x += step) {
                int label = comps.labels[y * w + x];
                if (label > 0 && keep[label]) ink.add(new int[]{x, y});
            }
        }
        if (ink.size() < 50) return 0;
        double best = 0, bestScore = -1;
        for (double a = -8; a <= 8.001; a += 0.25) {
            double s = sharpness(ink, a, h);
            if (s > bestScore) { bestScore = s; best = a; }
        }
        double coarse = best;
        for (double a = coarse - 0.25; a <= coarse + 0.25 + 1e-9; a += 0.05) {
            double s = sharpness(ink, a, h);
            if (s > bestScore) { bestScore = s; best = a; }
        }
        return best;
    }

    /** Rows of ink after tilting by `degrees`: well separated lines give a few very full rows -> big sum of squares. */
    private static double sharpness(List<int[]> ink, double degrees, int h) {
        double tan = Math.tan(Math.toRadians(degrees));
        int offset = (int) Math.ceil(Math.abs(tan) * WORK_SIZE) + 1;
        double[] rows = new double[h + 2 * offset];
        for (int[] p : ink) {
            int r = (int) Math.round(p[1] - p[0] * tan) + offset;
            if (r >= 0 && r < rows.length) rows[r]++;
        }
        double s = 0;
        for (double r : rows) s += r * r;
        return s;
    }

    /** Rotate around the centre (positive = counter-clockwise on screen), white outside, bilinear. */
    static int[] rotate(int[] img, int w, int h, double degrees) {
        double a = Math.toRadians(degrees), cos = Math.cos(a), sin = Math.sin(a);
        double cx = (w - 1) / 2.0, cy = (h - 1) / 2.0;
        int[] out = new int[w * h];
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                // where did this output pixel come from? (inverse rotation)
                double dx = x - cx, dy = y - cy;
                double sx = cx + dx * cos - dy * sin, sy = cy + dx * sin + dy * cos;
                int x0 = (int) Math.floor(sx), y0 = (int) Math.floor(sy);
                if (x0 < 0 || y0 < 0 || x0 >= w - 1 || y0 >= h - 1) { out[y * w + x] = WHITE; continue; }
                double fx = sx - x0, fy = sy - y0;
                double v = img[y0 * w + x0] * (1 - fx) * (1 - fy) + img[y0 * w + x0 + 1] * fx * (1 - fy)
                        + img[(y0 + 1) * w + x0] * (1 - fx) * fy + img[(y0 + 1) * w + x0 + 1] * fx * fy;
                out[y * w + x] = (int) Math.round(v);
            }
        }
        return out;
    }

    // ------------------------------------------------------------------ 4b. ruling

    /**
     * Erase printed ruling: horizontal strokes longer than w/12 and vertical ones longer than h/8, if thin.
     * Ruling is often thin and light gray, so it is detected on a lighter threshold and gaps of a few pixels
     * are bridged; where a dark (handwriting) stroke crosses it, the crossing is kept.
     */
    static void removeRuling(int[] page, int w, int h, int threshold) {
        int light = Math.max(threshold, 225);
        boolean[] faint = new boolean[w * h], ink = new boolean[w * h];
        for (int i = 0; i < page.length; i++) {
            faint[i] = page[i] <= light;
            ink[i] = page[i] <= threshold;
        }
        int gap = Math.max(3, Math.max(w, h) / 400);
        boolean[] horizontal = new boolean[w * h], vertical = new boolean[w * h];
        markLongRuns(faint, w, h, Math.max(40, w / 12), gap, true, horizontal);
        markLongRuns(faint, w, h, Math.max(40, h / 8), gap, false, vertical);
        int maxThickness = Math.max(4, Math.max(w, h) / 250);
        for (int i = 0; i < ink.length; i++) {
            if (horizontal[i] || vertical[i]) ink[i] = false;     // ruling crossing ruling is not a letter crossing
        }
        boolean[] erase = new boolean[w * h];
        for (int x = 0; x < w; x++) {                          // horizontal ruling, column by column
            int y = 0;
            while (y < h) {
                if (!horizontal[y * w + x]) { y++; continue; }
                int y0 = y;
                while (y < h && horizontal[y * w + x]) y++;
                int y1 = y - 1;
                boolean crossed = (y0 > 1 && (ink[(y0 - 1) * w + x] || ink[(y0 - 2) * w + x]))
                        || (y1 < h - 2 && (ink[(y1 + 1) * w + x] || ink[(y1 + 2) * w + x]));
                if (y1 - y0 + 1 <= maxThickness && !crossed) {
                    for (int yy = y0; yy <= y1; yy++) erase[yy * w + x] = true;
                }
            }
        }
        for (int y = 0; y < h; y++) {                          // vertical ruling (margin), row by row
            int x = 0;
            while (x < w) {
                if (!vertical[y * w + x]) { x++; continue; }
                int x0 = x;
                while (x < w && vertical[y * w + x]) x++;
                int x1 = x - 1;
                boolean crossed = (x0 > 1 && (ink[y * w + x0 - 1] || ink[y * w + x0 - 2]))
                        || (x1 < w - 2 && (ink[y * w + x1 + 1] || ink[y * w + x1 + 2]));
                if (x1 - x0 + 1 <= maxThickness && !crossed) {
                    for (int xx = x0; xx <= x1; xx++) erase[y * w + xx] = true;
                }
            }
        }
        for (int i = 0; i < page.length; i++) {
            if (erase[i]) page[i] = WHITE;
        }
    }

    /**
     * Mark pixels of straight runs at least `length` long. Gaps up to `gap` pixels are bridged, and the run may
     * drift up or down by a pixel (a ruled line is never perfectly straight): we follow it through a 3-pixel window.
     */
    private static void markLongRuns(boolean[] on, int w, int h, int length, int gap, boolean horizontal, boolean[] out) {
        int lines = horizontal ? h : w, along = horizontal ? w : h;
        for (int a = 0; a < lines; a++) {
            int start = -1, last = -1;
            for (int b = 0; b <= along; b++) {
                boolean hit = false;
                if (b < along) {
                    for (int d = -1; d <= 1 && !hit; d++) {
                        int aa = a + d;
                        if (aa >= 0 && aa < lines) hit = horizontal ? on[aa * w + b] : on[b * w + aa];
                    }
                }
                if (hit) {
                    if (start < 0) start = b;
                    last = b;
                } else if (start >= 0 && (b - last > gap || b == along)) {
                    if (last - start + 1 >= length) {
                        for (int bb = start; bb <= last; bb++) {
                            for (int d = -1; d <= 1; d++) {
                                int aa = a + d;
                                if (aa < 0 || aa >= lines) continue;
                                int i = horizontal ? aa * w + bb : bb * w + aa;
                                if (on[i]) out[i] = true;
                            }
                        }
                    }
                    start = -1;
                }
            }
        }
    }

    // ------------------------------------------------------------------ 5. pieces of ink

    static final class Components {
        int[] labels;
        int count;
        int[] x0, y0, x1, y1, area;

        static Components find(int[] img, int w, int h, int threshold) {
            Components c = new Components();
            c.labels = new int[w * h];
            List<int[]> boxes = new ArrayList<>();
            boxes.add(null);                                   // label 0 = paper
            int[] stack = new int[w * h];
            for (int start = 0; start < img.length; start++) {
                if (img[start] > threshold || c.labels[start] != 0) continue;
                int label = boxes.size();
                int[] box = {Integer.MAX_VALUE, Integer.MAX_VALUE, -1, -1, 0};
                int top = 0;
                stack[top++] = start;
                c.labels[start] = label;
                while (top > 0) {                              // flood fill, 8 neighbours
                    int p = stack[--top];
                    int x = p % w, y = p / w;
                    box[0] = Math.min(box[0], x); box[1] = Math.min(box[1], y);
                    box[2] = Math.max(box[2], x); box[3] = Math.max(box[3], y); box[4]++;
                    for (int dy = -1; dy <= 1; dy++) {
                        for (int dx = -1; dx <= 1; dx++) {
                            int xx = x + dx, yy = y + dy;
                            if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                            int q = yy * w + xx;
                            if (c.labels[q] == 0 && img[q] <= threshold) {
                                c.labels[q] = label;
                                stack[top++] = q;
                            }
                        }
                    }
                }
                boxes.add(box);
            }
            c.count = boxes.size() - 1;
            c.x0 = new int[c.count + 1]; c.y0 = new int[c.count + 1];
            c.x1 = new int[c.count + 1]; c.y1 = new int[c.count + 1]; c.area = new int[c.count + 1];
            for (int i = 1; i <= c.count; i++) {
                int[] b = boxes.get(i);
                c.x0[i] = b[0]; c.y0[i] = b[1]; c.x1[i] = b[2]; c.y1[i] = b[3]; c.area[i] = b[4];
            }
            return c;
        }

        /** Not handwriting: big pieces touching the photo's edge (desk, page border, shadows) and page-sized blobs. */
        boolean[] background(int w, int h) {
            boolean[] out = new boolean[count + 1];
            for (int i = 1; i <= count; i++) {
                int bw = x1[i] - x0[i] + 1, bh = y1[i] - y0[i] + 1;
                boolean edge = x0[i] == 0 || y0[i] == 0 || x1[i] == w - 1 || y1[i] == h - 1;
                boolean page = h > w / 5;                      // a page, not a photo of a single line (a strip)
                boolean big = bw > w / 4 || (page && bh > h / 4);
                boolean huge = bw > w * 0.6 || (page && bh > h / 2);   // no handwritten word is that big
                // big + touching the photo's edge = desk or page border; a small letter at the edge is kept
                out[i] = (edge && big) || huge;
            }
            return out;
        }

        /** Handwriting: not background, and not a 1-2 pixel speck (i-dots are kept: a few pixels at this scale). */
        boolean[] filter(int w, int h) {
            boolean[] background = background(w, h);
            boolean[] keep = new boolean[count + 1];
            for (int i = 1; i <= count; i++) {
                keep[i] = area[i] >= 3 && !background[i];
            }
            return keep;
        }

        int medianArea(boolean[] keep) {
            int[] areas = new int[count];
            int n = 0;
            for (int i = 1; i <= count; i++) {
                if (keep[i] && area[i] >= 20) areas[n++] = area[i];
            }
            if (n == 0) return 0;
            int[] a = Arrays.copyOf(areas, n);
            Arrays.sort(a);
            return a[n / 2];
        }

        int medianHeight(boolean[] keep) {
            int[] heights = new int[count];
            int n = 0;
            for (int i = 1; i <= count; i++) {
                if (keep[i] && area[i] >= 20) heights[n++] = y1[i] - y0[i] + 1;
            }
            if (n == 0) return 0;
            int[] h = Arrays.copyOf(heights, n);
            Arrays.sort(h);
            return h[n / 2];
        }
    }

    // ------------------------------------------------------------------ 6. bands

    static double[] smooth(double[] v, int radius) {
        double[] out = new double[v.length];
        double sum = 0;
        int n = 0;
        for (int i = 0; i < v.length + radius; i++) {
            if (i < v.length) { sum += v[i]; n++; }
            if (i - 2 * radius - 1 >= 0) { sum -= v[i - 2 * radius - 1]; n--; }
            int centre = i - radius;
            if (centre >= 0 && centre < v.length) out[centre] = sum / n;
        }
        return out;
    }

    /** Runs of rows with enough ink; runs about two lines tall are split at their weakest row. */
    static List<int[]> bands(double[] profile, int medianHeight) {
        double[] sorted = Arrays.stream(profile).filter(v -> v > 0).sorted().toArray();
        if (sorted.length == 0) return List.of();
        double level = 0.12 * sorted[(int) (sorted.length * 0.9)];

        List<int[]> runs = new ArrayList<>();
        int start = -1;
        for (int y = 0; y <= profile.length; y++) {
            boolean on = y < profile.length && profile[y] > level;
            if (on && start < 0) start = y;
            if (!on && start >= 0) { runs.add(new int[]{start, y - 1}); start = -1; }
        }
        int[] heights = runs.stream().mapToInt(r -> r[1] - r[0] + 1).filter(v -> v >= medianHeight / 2).sorted().toArray();
        int typical = heights.length == 0 ? medianHeight : heights[heights.length / 2];

        List<int[]> out = new ArrayList<>();
        for (int[] run : runs) split(profile, run[0], run[1], typical, out);
        return out;
    }

    private static void split(double[] profile, int from, int to, int typical, List<int[]> out) {
        int height = to - from + 1;
        if (height < 1.7 * typical) {
            out.add(new int[]{from, to});
            return;
        }
        // weakest row in the middle part; split only if it is a real valley
        int lo = from + height / 4, hi = to - height / 4, cut = lo;
        for (int y = lo; y <= hi; y++) if (profile[y] < profile[cut]) cut = y;
        double peakAbove = 0, peakBelow = 0;
        for (int y = from; y < cut; y++) peakAbove = Math.max(peakAbove, profile[y]);
        for (int y = cut + 1; y <= to; y++) peakBelow = Math.max(peakBelow, profile[y]);
        if (profile[cut] > 0.6 * Math.min(peakAbove, peakBelow)) {
            out.add(new int[]{from, to});
            return;
        }
        split(profile, from, cut, typical, out);
        split(profile, cut + 1, to, typical, out);
    }

    private static int nearestBand(List<int[]> bands, int y) {
        int best = 0, bestDistance = Integer.MAX_VALUE;
        for (int i = 0; i < bands.size(); i++) {
            int[] b = bands.get(i);
            int d = y < b[0] ? b[0] - y : y > b[1] ? y - b[1] : 0;
            if (d < bestDistance) { bestDistance = d; best = i; }
        }
        return best;
    }

    private static long median(long[] values) {
        if (values.length == 0) return 0;
        long[] v = values.clone();
        Arrays.sort(v);
        return v[v.length / 2];
    }

    // ------------------------------------------------------------------ 7. crops

    /** The line's box with only its own ink (plus a 2 px rim for the soft stroke edges); everything else is paper. */
    private static BufferedImage crop(int[] page, int[] labels, int[] lineOf, int line, int w,
                                      int x0, int y0, int x1, int y1) {
        int cw = x1 - x0 + 1, ch = y1 - y0 + 1, rim = 2;
        boolean[] near = new boolean[cw * ch];
        for (int y = 0; y < ch; y++) {
            for (int x = 0; x < cw; x++) {
                int label = labels[(y0 + y) * w + x0 + x];
                if (label <= 0 || lineOf[label] != line) continue;
                for (int dy = -rim; dy <= rim; dy++) {
                    for (int dx = -rim; dx <= rim; dx++) {
                        int yy = y + dy, xx = x + dx;
                        if (yy >= 0 && yy < ch && xx >= 0 && xx < cw) near[yy * cw + xx] = true;
                    }
                }
            }
        }
        int[] pixels = new int[cw * ch];
        for (int y = 0; y < ch; y++) {
            for (int x = 0; x < cw; x++) {
                int i = (y0 + y) * w + x0 + x;
                int label = labels[i];
                boolean other = label > 0 && lineOf[label] != line;      // ink of another line, or a speck
                pixels[y * cw + x] = near[y * cw + x] && !other ? page[i] : WHITE;
            }
        }
        BufferedImage out = new BufferedImage(cw, ch, BufferedImage.TYPE_BYTE_GRAY);
        out.getRaster().setSamples(0, 0, cw, ch, 0, pixels);
        return out;
    }

    /** Box corners in the straightened, shrunk page -> the same points in the original photo. */
    private static List<Point> corners(int x0, int y0, int x1, int y1, int w, int h, double skew, double scale) {
        double a = Math.toRadians(skew), cos = Math.cos(a), sin = Math.sin(a);
        double cx = (w - 1) / 2.0, cy = (h - 1) / 2.0;
        int[][] box = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
        List<Point> points = new ArrayList<>();
        for (int[] p : box) {
            double dx = p[0] - cx, dy = p[1] - cy;
            double sx = cx + dx * cos - dy * sin, sy = cy + dx * sin + dy * cos;   // same mapping as rotate()
            points.add(new Point((int) Math.round(sx * scale), (int) Math.round(sy * scale)));
        }
        return points;
    }
}
