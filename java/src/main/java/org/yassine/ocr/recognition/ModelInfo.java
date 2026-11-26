package org.yassine.ocr.recognition;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;

/** model/model_info.json, written by python/export_onnx.py (correction settings added by python/correct.py). */
@JsonIgnoreProperties(ignoreUnknown = true)
public record ModelInfo(
        String charset,
        int blank,
        int height,
        int maxWidth,
        int downsample,
        int padTo,
        String input,
        String output,
        WordCorrector.Settings correction       // null if correct.py has not been run
) {}
