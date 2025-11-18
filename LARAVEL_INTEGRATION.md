# Laravel Dashboard Integration Guide

## Overview
This guide explains how to integrate the Audio Threat Detection System with a Laravel backend.

## API Endpoint Specification

### POST /api/threats
Create a new threat alert.

**Headers:**
```
Content-Type: application/json
Authorization: Bearer {API_KEY}
Accept: application/json
```

**Request Body:**
```json
{
    "timestamp": "2024-01-15T10:30:00.000Z",
    "threat_type": "non_speech",
    "confidence": 0.95,
    "severity": "high",
    "location": "Classroom A",
    "device_id": "device_001",
    "details": {
        "class": "screaming",
        "all_probabilities": {
            "crying": 0.05,
            "shouting": 0.10,
            "screaming": 0.95,
            "banging": 0.02,
            "glass_breaking": 0.03,
            "normal": 0.01
        }
    }
}
```

**Response (201 Created):**
```json
{
    "success": true,
    "message": "Threat alert created successfully",
    "data": {
        "id": 123,
        "timestamp": "2024-01-15T10:30:00.000Z",
        "threat_type": "non_speech",
        "severity": "high",
        "status": "pending"
    }
}
```

## Laravel Implementation

### 1. Create Migration

```bash
php artisan make:migration create_threats_table
```

```php
<?php
// database/migrations/xxxx_xx_xx_create_threats_table.php

use Illuminate\Database\Migrations\Migration;
use Illuminate\Database\Schema\Blueprint;
use Illuminate\Support\Facades\Schema;

return new class extends Migration
{
    public function up()
    {
        Schema::create('threats', function (Blueprint $table) {
            $table->id();
            $table->timestamp('detected_at');
            $table->string('threat_type'); // 'non_speech' or 'speech'
            $table->float('confidence', 8, 4);
            $table->enum('severity', ['low', 'medium', 'high', 'critical']);
            $table->string('location')->nullable();
            $table->string('device_id');
            $table->json('details')->nullable();
            $table->enum('status', ['pending', 'reviewed', 'resolved', 'false_positive'])
                ->default('pending');
            $table->text('notes')->nullable();
            $table->timestamp('reviewed_at')->nullable();
            $table->foreignId('reviewed_by')->nullable()->constrained('users');
            $table->timestamps();
            
            // Indexes
            $table->index('detected_at');
            $table->index('threat_type');
            $table->index('severity');
            $table->index('device_id');
            $table->index('status');
        });
    }

    public function down()
    {
        Schema::dropIfExists('threats');
    }
};
```

### 2. Create Model

```bash
php artisan make:model Threat
```

```php
<?php
// app/Models/Threat.php

namespace App\Models;

use Illuminate\Database\Eloquent\Model;
use Illuminate\Database\Eloquent\Factories\HasFactory;

class Threat extends Model
{
    use HasFactory;

    protected $fillable = [
        'detected_at',
        'threat_type',
        'confidence',
        'severity',
        'location',
        'device_id',
        'details',
        'status',
        'notes',
        'reviewed_at',
        'reviewed_by',
    ];

    protected $casts = [
        'detected_at' => 'datetime',
        'details' => 'array',
        'reviewed_at' => 'datetime',
        'confidence' => 'float',
    ];

    public function reviewer()
    {
        return $this->belongsTo(User::class, 'reviewed_by');
    }

    public function scopeUnresolved($query)
    {
        return $query->whereIn('status', ['pending', 'reviewed']);
    }

    public function scopeHighPriority($query)
    {
        return $query->whereIn('severity', ['high', 'critical']);
    }
}
```

### 3. Create Controller

```bash
php artisan make:controller Api/ThreatController
```

```php
<?php
// app/Http/Controllers/Api/ThreatController.php

namespace App\Http\Controllers\Api;

use App\Http\Controllers\Controller;
use App\Models\Threat;
use Illuminate\Http\Request;
use Illuminate\Support\Facades\Validator;

class ThreatController extends Controller
{
    public function store(Request $request)
    {
        $validator = Validator::make($request->all(), [
            'timestamp' => 'required|date',
            'threat_type' => 'required|in:non_speech,speech',
            'confidence' => 'required|numeric|min:0|max:1',
            'severity' => 'required|in:low,medium,high,critical',
            'location' => 'nullable|string|max:255',
            'device_id' => 'required|string|max:255',
            'details' => 'nullable|json',
        ]);

        if ($validator->fails()) {
            return response()->json([
                'success' => false,
                'errors' => $validator->errors()
            ], 422);
        }

        $threat = Threat::create([
            'detected_at' => $request->timestamp,
            'threat_type' => $request->threat_type,
            'confidence' => $request->confidence,
            'severity' => $request->severity,
            'location' => $request->location,
            'device_id' => $request->device_id,
            'details' => $request->details,
            'status' => 'pending',
        ]);

        // Trigger real-time notification (optional)
        // event(new ThreatDetected($threat));

        return response()->json([
            'success' => true,
            'message' => 'Threat alert created successfully',
            'data' => $threat
        ], 201);
    }

    public function index(Request $request)
    {
        $query = Threat::query();

        // Filters
        if ($request->has('status')) {
            $query->where('status', $request->status);
        }

        if ($request->has('severity')) {
            $query->where('severity', $request->severity);
        }

        if ($request->has('device_id')) {
            $query->where('device_id', $request->device_id);
        }

        // Date range
        if ($request->has('from')) {
            $query->where('detected_at', '>=', $request->from);
        }

        if ($request->has('to')) {
            $query->where('detected_at', '<=', $request->to);
        }

        $threats = $query->orderBy('detected_at', 'desc')
                        ->paginate($request->get('per_page', 15));

        return response()->json($threats);
    }
}
```

### 4. Define Routes

```php
<?php
// routes/api.php

use App\Http\Controllers\Api\ThreatController;
use Illuminate\Support\Facades\Route;

Route::middleware('auth:sanctum')->group(function () {
    Route::post('/threats', [ThreatController::class, 'store']);
    Route::get('/threats', [ThreatController::class, 'index']);
});
```

### 5. Generate API Token

```bash
php artisan make:command GenerateApiToken
```

Use Laravel Sanctum for API authentication.

## Python Configuration

Update `.env` file:
```bash
API_KEY=your_generated_sanctum_token_here
API_ENDPOINT=https://your-domain.com/api/threats
```

## Testing the Integration

### Test with cURL
```bash
curl -X POST https://your-domain.com/api/threats \
  -H "Authorization: Bearer YOUR_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "timestamp": "2024-01-15T10:30:00Z",
    "threat_type": "non_speech",
    "confidence": 0.95,
    "severity": "high",
    "location": "Classroom A",
    "device_id": "device_001",
    "details": "{\"class\":\"screaming\"}"
  }'
```

### Test with Python
```python
from api.alert_service import AlertService

config = {
    'api_endpoint': 'https://your-domain.com/api/threats',
    'api_key': 'your_token_here',
    'retry_attempts': 3,
    'retry_delay': 2,
    'alert_cooldown': 10
}

alert_service = AlertService(config)

alert_data = {
    'timestamp': '2024-01-15T10:30:00Z',
    'threat_type': 'non_speech',
    'confidence': 0.95,
    'location': 'Classroom A',
    'device_id': 'device_001',
    'details': {'class': 'screaming'}
}

success = alert_service.send_alert(alert_data)
print(f"Alert sent: {success}")
```

## Dashboard Features (Recommended)

1. **Real-time Alerts**: Use Laravel Echo + Pusher/Socket.io
2. **Threat Map**: Show device locations with threat markers
3. **Analytics**: Charts for threat frequency, types, severity
4. **Device Management**: Register and monitor edge devices
5. **Alert History**: Searchable, filterable threat log
6. **User Management**: Role-based access control
7. **Notifications**: Email/SMS alerts for high-severity threats

## Security Considerations

1. Use HTTPS for all API communications
2. Implement rate limiting
3. Validate and sanitize all inputs
4. Use API tokens with expiration
5. Log all threat alerts for audit trail
6. Implement CORS properly
7. Use database transactions for critical operations

