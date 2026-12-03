package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/segmentio/kafka-go"
)

type Order struct {
	OrderID   string    `json:"order_id"`
	UserID    string    `json:"user_id"`
	Amount    float64   `json:"amount"`
	CreatedAt time.Time `json:"created_at"`
}

func main() {
	groupID := os.Getenv("KAFKA_GROUP")
	if groupID == "" {
		groupID = "notification-service"
	}

	reader := kafka.NewReader(kafka.ReaderConfig{
		Brokers:        []string{"localhost:9092"},
		Topic:          "orders.created",
		GroupID:        groupID,
		MinBytes:       1,
		MaxBytes:       10e6,
		CommitInterval: 0,
		StartOffset:    kafka.FirstOffset,
	})

	defer reader.Close()

	ctx, stop := signal.NotifyContext(
		context.Background(),
		os.Interrupt,
		syscall.SIGTERM,
	)
	defer stop()

	fmt.Println("=== KAFKA ORDER CONSUMER ===")
	fmt.Println("Group:", groupID)
	fmt.Println("Waiting for messages...")

	for {
		msg, err := reader.FetchMessage(ctx)

		if err != nil {
			if ctx.Err() != nil {
				fmt.Println("Consumer stopped")
				return
			}

			log.Println("Fetch error:", err)
			time.Sleep(time.Second)
			continue
		}

		var order Order

		if err := json.Unmarshal(msg.Value, &order); err != nil {
			log.Printf(
				"Invalid JSON at partition=%d offset=%d: %v\n",
				msg.Partition, msg.Offset, err,
			)
			// Demo: không commit dữ liệu lỗi, dừng để xử lý.
			return
		}

		fmt.Println("\n----------------------------")
		fmt.Println("Received new order")
		fmt.Println("OrderID:", order.OrderID)
		fmt.Println("UserID:", order.UserID)
		fmt.Println("Amount:", order.Amount)
		fmt.Println("Partition:", msg.Partition)
		fmt.Println("Offset:", msg.Offset)

		if err := processOrder(order); err != nil {
			log.Println("Process error:", err)
			return
		}

		// Commit chỉ sau khi xử lý thành công.
		if err := reader.CommitMessages(ctx, msg); err != nil {
			log.Println("Commit error:", err)
			return
		}

		fmt.Printf(
			"Committed next offset: %d\n",
			msg.Offset+1,
		)
	}
}

func processOrder(order Order) error {
	fmt.Println("Sending notification for:", order.OrderID)

	// Giả lập tác vụ gửi thông báo.
	time.Sleep(500 * time.Millisecond)

	fmt.Println("Notification processed successfully")
	return nil
}
