package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"os/signal"
	"syscall"

	"github.com/segmentio/kafka-go"
)

type Order struct {
	ID           int64  `json:"id"`
	CustomerName string `json:"customer_name"`
	TotalAmount  string `json:"total_amount"`
	Status       string `json:"status"`
	CreatedAt    any    `json:"created_at"`
}

type CDCEvent struct {
	Before *Order `json:"before"`
	After  *Order `json:"after"`
	Op     string `json:"op"`

	Source struct {
		DB    string `json:"db"`
		Table string `json:"table"`
		LSN   any    `json:"lsn"`
	} `json:"source"`
}

func main() {
	groupID := os.Getenv("KAFKA_GROUP")
	if groupID == "" {
		groupID = "go-cdc-consumer"
	}

	reader := kafka.NewReader(kafka.ReaderConfig{
		Brokers: []string{
			"localhost:9092",
		},
		Topic:   "booking.public.orders",
		GroupID: groupID,

		MinBytes: 1,
		MaxBytes: 10e6,

		// Commit trực tiếp khi gọi CommitMessages.
		CommitInterval: 0,

		// Áp dụng khi group chưa có committed offset.
		StartOffset: kafka.FirstOffset,
	})

	defer reader.Close()

	ctx, stop := signal.NotifyContext(
		context.Background(),
		os.Interrupt,
		syscall.SIGTERM,
	)
	defer stop()

	log.Println("CDC Consumer started")
	log.Println("Consumer group:", groupID)

	for {
		msg, err := reader.FetchMessage(ctx)

		if err != nil {
			if ctx.Err() != nil {
				log.Println("Consumer stopped")
				return
			}

			log.Println("Fetch error:", err)
			return
		}

		fmt.Println("\n==============================")
		fmt.Printf(
			"Partition=%d Offset=%d\n",
			msg.Partition,
			msg.Offset,
		)

		// Debezium có thể gửi tombstone:
		// key tồn tại nhưng value = null.
		if len(msg.Value) == 0 ||
			string(msg.Value) == "null" {

			fmt.Println("TOMBSTONE event")

			if err := reader.CommitMessages(ctx, msg); err != nil {
				log.Println("Commit failed:", err)
				return
			}

			continue
		}

		var event CDCEvent

		if err := json.Unmarshal(msg.Value, &event); err != nil {
			log.Println("Invalid CDC JSON:", err)
			// Không commit event lỗi.
			return
		}

		switch event.Op {
		case "r":
			fmt.Println("SNAPSHOT READ")
			printOrder("After", event.After)

		case "c":
			fmt.Println("INSERT")
			printOrder("After", event.After)

		case "u":
			fmt.Println("UPDATE")
			printOrder("Before", event.Before)
			printOrder("After", event.After)

		case "d":
			fmt.Println("DELETE")
			printOrder("Before", event.Before)

		default:
			fmt.Println("Other operation:", event.Op)
		}

		fmt.Println("PostgreSQL LSN:", event.Source.LSN)

		// Demo: coi việc in event là xử lý thành công.
		if err := reader.CommitMessages(ctx, msg); err != nil {
			log.Println("Commit failed:", err)
			return
		}

		fmt.Println("Committed offset:", msg.Offset+1)
	}
}

func printOrder(label string, order *Order) {
	if order == nil {
		fmt.Println(label, ": nil")
		return
	}

	fmt.Printf(
		"%s: ID=%d Customer=%s Amount=%s Status=%s\n",
		label,
		order.ID,
		order.CustomerName,
		order.TotalAmount,
		order.Status,
	)
}
