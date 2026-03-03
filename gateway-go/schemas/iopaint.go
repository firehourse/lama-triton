package schemas

type InpaintRequest struct {
	Image                     string `json:"image" binding:"required"`
	Mask                      string `json:"mask" binding:"required"`
	LDMSteps                  int    `json:"ldm_steps,omitempty"`
	LDMSampler                string `json:"ldm_sampler,omitempty"`
	ZitsWireframe             bool   `json:"zits_wireframe,omitempty"`
	HDStrategy                string `json:"hd_strategy,omitempty"`
	HDStrategyCropMargin      int    `json:"hd_strategy_crop_margin,omitempty"`
	HDStrategyCropTriggerSize int    `json:"hd_strategy_crop_trigger_size,omitempty"`
	HDStrategyResizeLimit     int    `json:"hd_strategy_resize_limit,omitempty"`
	Prompt                    string `json:"prompt,omitempty"`
	NegativePrompt            string `json:"negative_prompt,omitempty"`
	UseKerasUpscale           bool   `json:"use_keras_upscale,omitempty"`
	CroperX                   int    `json:"croper_x,omitempty"`
	CroperY                   int    `json:"croper_y,omitempty"`
	CroperHeight              int    `json:"croper_height,omitempty"`
	CroperWidth               int    `json:"croper_width,omitempty"`
	UseExtrapolate            bool   `json:"use_extrapolate,omitempty"`
}

type PreprocessedInpaintRequest struct {
	ImageTensorB64 string  `json:"image_tensor_b64" binding:"required"`
	MaskTensorB64  string  `json:"mask_tensor_b64" binding:"required"`
	ImageShape     []int64 `json:"image_shape" binding:"required"`
	MaskShape      []int64 `json:"mask_shape" binding:"required"`
	OriginalHeight int     `json:"original_height" binding:"required"`
	OriginalWidth  int     `json:"original_width" binding:"required"`
}
