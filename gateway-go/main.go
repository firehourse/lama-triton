package main

import (
	"encoding/base64"
	"fmt"
	"image"
	"image/color"
	"log"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/devork/lama-triton/gateway-go/schemas"
	"github.com/devork/lama-triton/gateway-go/triton"
	"github.com/disintegration/imaging"
	"github.com/gin-contrib/cors"
	"github.com/gin-gonic/gin"
)

var (
	tritonURL    = getEnv("TRITON_URL", "localhost:8001")
	modelName    = getEnv("TRITON_MODEL_NAME", "lama_ensemble")
	tritonClient *triton.Client
)

func main() {
	var err error
	tritonClient, err = triton.NewClient(tritonURL)
	if err != nil {
		log.Fatalf("Failed to initialize Triton gRPC client: %v", err)
	}

	r := gin.Default()
	r.Use(cors.Default())

	r.GET("/health", checkHealth)
	r.POST("/api/v1/inpaint", handleInpaint)

	port := getEnv("PORT", "8080")
	log.Printf("Go Gateway starting on port %s", port)
	if err := r.Run(":" + port); err != nil {
		log.Fatalf("Failed to start server: %v", err)
	}
}

func getEnv(key, defaultValue string) string {
	if value, exists := os.LookupEnv(key); exists {
		return value
	}
	return defaultValue
}

func checkHealth(c *gin.Context) {
	c.JSON(http.StatusOK, gin.H{
		"status": "ok",
		"mode":   "ensemble_cpp_grpc",
	})
}

func handleInpaint(c *gin.Context) {
	var req schemas.InpaintRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": "Invalid request body"})
		return
	}

	tDecodeStart := time.Now()
	imageRaw, err := decodeBase64Part(req.Image)
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("failed to decode image: %v", err)})
		return
	}
	maskRaw, err := decodeBase64Part(req.Mask)
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("failed to decode mask: %v", err)})
		return
	}
	log.Printf("Base64 decode time: %v", time.Since(tDecodeStart))

	tInferStart := time.Now()
	outputData, shape, err := tritonClient.InferEnsemble(c.Request.Context(), modelName, imageRaw, maskRaw)
	if err != nil {
		c.JSON(http.StatusBadGateway, gin.H{"error": fmt.Sprintf("inference failed: %v", err)})
		return
	}
	tInference := time.Since(tInferStart)
	log.Printf("Triton gRPC inference time: %v", tInference)

	// Post-processing
	// shape is [original_h, original_w] from ORIGINAL_SHAPE.
	hOrig, wOrig := int(shape[0]), int(shape[1])
	hPadded := (hOrig + 7) / 8 * 8
	wPadded := (wOrig + 7) / 8 * 8

	img := postProcess(outputData, hPadded, wPadded, hOrig, wOrig)

	tEncodeStart := time.Now()
	// Encode as PNG Base64
	var buf strings.Builder
	encoder := base64.NewEncoder(base64.StdEncoding, &buf)
	// io.Pipe or builder to avoid memory copy?
	if err := imaging.Encode(encoder, img, imaging.PNG); err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": "Failed to encode result image"})
		return
	}
	encoder.Close()

	resultB64 := buf.String()
	log.Printf("Result encoding time: %v", time.Since(tEncodeStart))

	c.Header("X-Inference-Time-Ms", fmt.Sprintf("%.1f", float64(tInference.Milliseconds())))
	c.String(http.StatusOK, resultB64)
}

func decodeBase64Part(s string) ([]byte, error) {
	if strings.Contains(s, ",") {
		s = s[strings.Index(s, ",")+1:]
	}
	return base64.StdEncoding.DecodeString(s)
}

func postProcess(data []float32, hPadded, wPadded, hOrig, wOrig int) image.Image {
	// Data format: [3][H_padded][W_padded]
	img := image.NewRGBA(image.Rect(0, 0, wOrig, hOrig))

	for y := 0; y < hOrig; y++ {
		for x := 0; x < wOrig; x++ {
			// Channel-first to Channel-last conversion
			rIdx := 0*hPadded*wPadded + y*wPadded + x
			gIdx := 1*hPadded*wPadded + y*wPadded + x
			bIdx := 2*hPadded*wPadded + y*wPadded + x

			r := uint8(clamp(data[rIdx] * 255))
			g := uint8(clamp(data[gIdx] * 255))
			b := uint8(clamp(data[bIdx] * 255))

			img.Set(x, y, color.RGBA{R: r, G: g, B: b, A: 255})
		}
	}
	return img
}

func clamp(v float32) float32 {
	if v < 0 {
		return 0
	}
	if v > 255 {
		return 255
	}
	return v
}
