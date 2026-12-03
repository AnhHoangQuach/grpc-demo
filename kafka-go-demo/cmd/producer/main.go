package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"strconv"
	"strings"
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
	writer := &kafka.Writer{
		Addr:         kafka.TCP("localhost:9092"),
		Topic:        "orders.created",
		Balancer:     &kafka.Hash{},
		RequiredAcks: kafka.RequireAll,
	}

	defer writer.Close()

	fmt.Println("=== KAFKA ORDER PRODUCER ===")
	fmt.Println("Nhap: ORDER_ID,USER_ID,AMOUNT")
	fmt.Println("Vi du: ORD-001,U-01,150000")
	fmt.Println("Nhap 'exit' de thoat")

	scanner := bufio.NewScanner(os.Stdin)

	for {
		fmt.Print("\n> ")

		if !scanner.Scan() {
			break
		}

		input := strings.TrimSpace(scanner.Text())

		if strings.EqualFold(input, "exit") {
			break
		}

		fields := strings.Split(input, ",")

		if len(fields) != 3 {
			fmt.Println("Sai format! Vi du: ORD-001,U-01,150000")
			continue
		}

		orderID := strings.TrimSpace(fields[0])
		userID := strings.TrimSpace(fields[1])

		amount, err := strconv.ParseFloat(
			strings.TrimSpace(fields[2]), 64,
		)
		if err != nil || orderID == "" || userID == "" || amount < 0 {
			fmt.Println("Du lieu khong hop le")
			continue
		}

		order := Order{
			OrderID:   orderID,
			UserID:    userID,
			Amount:    amount,
			CreatedAt: time.Now().UTC(),
		}

		data, err := json.Marshal(order)
		if err != nil {
			log.Println("JSON error:", err)
			continue
		}

		ctx, cancel := context.WithTimeout(
			context.Background(),
			10*time.Second,
		)

		err = writer.WriteMessages(ctx, kafka.Message{
			Key:   []byte(order.OrderID),
			Value: data,
		})

		cancel()

		if err != nil {
			log.Println("Kafka write error:", err)
			continue
		}

		fmt.Printf(
			"Sent: OrderID=%s UserID=%s Amount=%.0f\n",
			order.OrderID, order.UserID, order.Amount,
		)
	}

	if err := scanner.Err(); err != nil {
		log.Println("Input error:", err)
	}
}
