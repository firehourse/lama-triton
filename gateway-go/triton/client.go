package triton

import (
	"context"
	"fmt"

	"github.com/Trendyol/go-triton-client/base"
	"github.com/Trendyol/go-triton-client/client/grpc"
)

type Client struct {
	baseClient base.Client
}

func NewClient(url string) (*Client, error) {
	// url, verbose, connectionTimeout, networkTimeout, ssl, insecureConnection, keepAlive, logger
	c, err := grpc.NewClient(url, false, 5, 30, false, false, nil, nil)
	if err != nil {
		return nil, fmt.Errorf("failed to create triton grpc client: %w", err)
	}
	return &Client{baseClient: c}, nil
}

func (c *Client) InferEnsemble(ctx context.Context, modelName string, imageRaw, maskRaw []byte) ([]float32, []int32, error) {
	// Create InferInput
	imageInput := grpc.NewInferInput("IMAGE_RAW", "BYTES", []int64{1}, nil)
	if err := imageInput.SetData([][]byte{imageRaw}, true); err != nil {
		return nil, nil, fmt.Errorf("failed to set IMAGE_RAW data: %w", err)
	}

	maskInput := grpc.NewInferInput("MASK_RAW", "BYTES", []int64{1}, nil)
	if err := maskInput.SetData([][]byte{maskRaw}, true); err != nil {
		return nil, nil, fmt.Errorf("failed to set MASK_RAW data: %w", err)
	}

	inputs := []base.InferInput{imageInput, maskInput}
	outputs := []base.InferOutput{
		grpc.NewInferOutput("OUTPUT_IMAGE", nil),
		grpc.NewInferOutput("ORIGINAL_SHAPE", nil),
	}

	// name, version, inputs, outputs, options
	res, err := c.baseClient.Infer(ctx, modelName, "", inputs, outputs, nil)
	if err != nil {
		return nil, nil, fmt.Errorf("inference failed: %w", err)
	}

	// Get results using AsXXXSlice methods
	outputImage, err := res.AsFloat32Slice("OUTPUT_IMAGE")
	if err != nil {
		return nil, nil, fmt.Errorf("failed to get OUTPUT_IMAGE as float32 slice: %w", err)
	}

	originalShape, err := res.AsInt32Slice("ORIGINAL_SHAPE")
	if err != nil {
		return nil, nil, fmt.Errorf("failed to get ORIGINAL_SHAPE as int32 slice: %w", err)
	}

	return outputImage, originalShape, nil
}
